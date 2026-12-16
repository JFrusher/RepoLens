//! Cross-file near-duplicate detection.
//!
//! Candidate pairs come from an inverted index over structural subtree hashes (identifier- and
//! literal-blind, so renamed clones match); a pair is a candidate when the Jaccard similarity of its
//! hash sets reaches `jaccard_min`, and is confirmed when the Normalized Compression Distance of the
//! two source texts is at most `ncd_max`. Confirmed pairs are merged into clusters.

use flate2::{Compression, write::ZlibEncoder};
use repolens_core_parser::ParsedFile;
use serde::Serialize;
use std::collections::HashMap;
use std::io::Write;

#[derive(Debug, Clone)]
pub struct CloneParams {
    pub min_lines: usize,
    pub min_nodes: u32,
    pub jaccard_min: f64,
    pub ncd_max: f64,
    /// Shingles shared by more functions than this are boilerplate and not indexed.
    pub posting_cap: usize,
}

impl Default for CloneParams {
    fn default() -> Self {
        CloneParams {
            min_lines: 5,
            min_nodes: 20,
            jaccard_min: 0.6,
            ncd_max: 0.6,
            posting_cap: 64,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct CloneMember {
    #[serde(skip)]
    pub file_idx: usize,
    #[serde(skip)]
    pub func_idx: usize,
    pub path: String,
    pub name: String,
    pub start_line: usize,
    pub end_line: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct CloneCluster {
    pub members: Vec<CloneMember>,
    pub files: usize,
    pub total_lines: usize,
    pub mean_jaccard: f64,
    pub mean_ncd: f64,
}

fn compressed_len(b: &[u8]) -> usize {
    let mut e = ZlibEncoder::new(Vec::new(), Compression::best());
    e.write_all(b).expect("writing to a Vec cannot fail");
    e.finish()
        .expect("finishing a Vec-backed encoder cannot fail")
        .len()
}

/// Normalized Compression Distance with zlib as the compressor; 0 = identical, ~1 = unrelated.
pub fn ncd(a: &[u8], b: &[u8]) -> f64 {
    let (ca, cb) = (compressed_len(a), compressed_len(b));
    let cab = compressed_len(&[a, b].concat());
    (cab.saturating_sub(ca.min(cb))) as f64 / ca.max(cb).max(1) as f64
}

/// Jaccard similarity of two sorted, deduplicated hash lists.
pub fn jaccard_sorted(a: &[u64], b: &[u64]) -> f64 {
    let (mut i, mut j, mut shared) = (0, 0, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                shared += 1;
                i += 1;
                j += 1;
            }
        }
    }
    let union = a.len() + b.len() - shared;
    if union == 0 {
        0.0
    } else {
        shared as f64 / union as f64
    }
}

fn find(parent: &mut [usize], x: usize) -> usize {
    let mut root = x;
    while parent[root] != root {
        root = parent[root];
    }
    let mut cur = x;
    while parent[cur] != root {
        cur = std::mem::replace(&mut parent[cur], root);
    }
    root
}

pub fn find_clones(files: &[ParsedFile], p: &CloneParams) -> Vec<CloneCluster> {
    let eligible: Vec<(usize, usize)> = files
        .iter()
        .enumerate()
        .flat_map(|(fi, f)| {
            f.funcs
                .iter()
                .enumerate()
                .filter(|(_, g)| g.lines() >= p.min_lines && g.nodes >= p.min_nodes)
                .map(move |(gi, _)| (fi, gi))
        })
        .collect();
    let shingles = |e: usize| &files[eligible[e].0].funcs[eligible[e].1].shingles;

    let mut postings: HashMap<u64, Vec<usize>> = HashMap::new();
    for e in 0..eligible.len() {
        for h in shingles(e) {
            postings.entry(*h).or_default().push(e);
        }
    }
    let mut shared: HashMap<(usize, usize), usize> = HashMap::new();
    for list in postings
        .values()
        .filter(|l| l.len() >= 2 && l.len() <= p.posting_cap)
    {
        for (x, &a) in list.iter().enumerate() {
            for &b in &list[x + 1..] {
                if eligible[a].0 != eligible[b].0
                    && files[eligible[a].0].lang == files[eligible[b].0].lang
                {
                    *shared.entry((a, b)).or_default() += 1;
                }
            }
        }
    }
    let mut pairs: Vec<((usize, usize), usize)> = shared.into_iter().collect();
    pairs.sort_unstable();

    let mut parent: Vec<usize> = (0..eligible.len()).collect();
    let mut edges: Vec<(usize, usize, f64, f64)> = vec![];
    for ((a, b), s) in pairs {
        let jac = s as f64 / (shingles(a).len() + shingles(b).len() - s) as f64;
        if jac < p.jaccard_min {
            continue;
        }
        let (fa, ga) = eligible[a];
        let (fb, gb) = eligible[b];
        let d = ncd(
            files[fa].func_source(&files[fa].funcs[ga]).as_bytes(),
            files[fb].func_source(&files[fb].funcs[gb]).as_bytes(),
        );
        if d <= p.ncd_max {
            let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
            parent[ra] = rb;
            edges.push((a, b, jac, d));
        }
    }

    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for e in 0..eligible.len() {
        let r = find(&mut parent, e);
        groups.entry(r).or_default().push(e);
    }
    let mut clusters: Vec<CloneCluster> = groups
        .into_iter()
        .filter(|(_, m)| m.len() >= 2)
        .map(|(_, mut m)| {
            m.sort_unstable();
            let mut members: Vec<CloneMember> = m
                .iter()
                .map(|e| {
                    let (fi, gi) = eligible[*e];
                    let g = &files[fi].funcs[gi];
                    CloneMember {
                        file_idx: fi,
                        func_idx: gi,
                        path: files[fi].path.clone(),
                        name: g.name.clone(),
                        start_line: g.start_line,
                        end_line: g.end_line,
                    }
                })
                .collect();
            members.sort_by(|a, b| (&a.path, a.start_line).cmp(&(&b.path, b.start_line)));
            let mine: Vec<&(usize, usize, f64, f64)> =
                edges.iter().filter(|e| m.contains(&e.0)).collect();
            CloneCluster {
                files: members
                    .iter()
                    .map(|x| &x.path)
                    .collect::<std::collections::BTreeSet<_>>()
                    .len(),
                total_lines: members.iter().map(|x| x.end_line - x.start_line + 1).sum(),
                mean_jaccard: mine.iter().map(|e| e.2).sum::<f64>() / mine.len() as f64,
                mean_ncd: mine.iter().map(|e| e.3).sum::<f64>() / mine.len() as f64,
                members,
            }
        })
        .collect();
    clusters.sort_by(|a, b| {
        b.total_lines
            .cmp(&a.total_lines)
            .then_with(|| a.members[0].path.cmp(&b.members[0].path))
            .then(a.members[0].start_line.cmp(&b.members[0].start_line))
    });
    clusters
}

#[cfg(test)]
mod tests {
    use super::*;
    use repolens_core_parser::{Lang, parse};

    const BODY: &str = "(rows, key):\n    out = {}\n    for row in rows:\n        if row.get(key) is None:\n            continue\n        out.setdefault(row[key], []).append(row)\n    total = 0\n    for k in out:\n        total += len(out[k])\n    return out, total\n";

    fn pf(path: &str, src: String) -> ParsedFile {
        parse(Lang::Python, path, src).unwrap()
    }

    #[test]
    fn ncd_orders_similarity() {
        let a = BODY.repeat(3);
        let b = BODY.replace("rows", "items").repeat(3);
        let c = "completely different text about pelicans and tides ".repeat(8);
        assert!(ncd(a.as_bytes(), a.as_bytes()) < 0.1);
        assert!(ncd(a.as_bytes(), b.as_bytes()) < ncd(a.as_bytes(), c.as_bytes()));
        assert_eq!(jaccard_sorted(&[1, 2, 3], &[2, 3, 4]), 0.5);
        assert_eq!(jaccard_sorted(&[], &[]), 0.0);
    }

    #[test]
    fn renamed_cross_file_clones_cluster_but_unrelated_do_not() {
        let files = vec![
            pf("a.py", format!("def group_a{BODY}")),
            pf("b.py", format!("def bucket_b{}", BODY.replace("rows", "items").replace("out", "acc"))),
            pf("c.py", "def other(n):\n    a = 1\n    b = 2\n    c = a + b + n\n    d = c * 2\n    print(d)\n    return [x for x in range(d) if x % 2]\n".to_string()),
        ];
        let c = find_clones(&files, &CloneParams::default());
        assert_eq!(c.len(), 1, "{c:?}");
        assert_eq!(c[0].files, 2);
        assert!(c[0].mean_jaccard >= 0.6 && c[0].mean_ncd <= 0.6);
    }

    #[test]
    fn same_file_duplicates_are_not_cross_file_clones() {
        let src = format!("def one{BODY}\ndef two{BODY}");
        assert!(find_clones(&[pf("a.py", src)], &CloneParams::default()).is_empty());
    }
}
