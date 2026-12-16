//! Dependency / call-graph topology.
//!
//! Symbols are functions (anonymous callbacks excluded); call edges are resolved by simple name
//! (same-file candidates win, otherwise unambiguous repo-wide matches). File-level edges combine
//! resolved imports and cross-file calls and feed the normalised-Laplacian spectrum.

use nalgebra::DMatrix;
use repolens_core_parser::ParsedFile;
use serde::Serialize;
use std::collections::{BTreeSet, HashMap};

/// Names resolving to more candidates than this are treated as unresolvable (e.g. `get`, `run`).
const MAX_AMBIGUITY: usize = 8;
/// The dense eigendecomposition is cubic; larger graphs use the highest-degree induced subgraph.
const SPECTRAL_CAP: usize = 1200;
const MAX_IMPORT_MATCHES: usize = 3;

#[derive(Debug, Clone, Serialize)]
pub struct Symbol {
    pub file_idx: usize,
    pub func_idx: usize,
    pub name: String,
    pub path: String,
    pub line: usize,
    /// Entry points and framework hooks that legitimately have no callers.
    pub exempt: bool,
    pub exported: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Dist {
    pub mean: f64,
    pub p90: f64,
    pub max: f64,
    pub gini: f64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Spectrum {
    pub nodes: usize,
    pub edges: usize,
    pub components: usize,
    /// Second-smallest eigenvalue of the largest component's normalised Laplacian.
    pub algebraic_connectivity: f64,
    pub lambda_max: f64,
    pub mean: f64,
    pub std: f64,
    pub truncated: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct TopologySummary {
    pub symbols: usize,
    pub call_edges: usize,
    pub fan_in: Dist,
    pub fan_out: Dist,
    pub max_call_depth: usize,
    pub mean_root_depth: f64,
    pub orphan_ratio: f64,
    pub spectrum: Spectrum,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct FileTopology {
    pub fan_in: u32,
    pub fan_out: u32,
    pub internal_symbols: usize,
    pub orphans: usize,
    pub orphan_ratio: f64,
}

pub struct Topology {
    pub symbols: Vec<Symbol>,
    pub fan_in: Vec<u32>,
    pub fan_out: Vec<u32>,
    pub orphan: Vec<bool>,
    pub per_file: Vec<FileTopology>,
    pub summary: TopologySummary,
}

fn last_segment(callee: &str) -> &str {
    callee
        .rsplit(['.', ':', '>'])
        .next()
        .unwrap_or(callee)
        .trim_end_matches('!')
}

fn is_exempt(name: &str, path: &str) -> bool {
    let p = path.to_lowercase();
    name == "main"
        || (name.starts_with("__") && name.ends_with("__"))
        || name.starts_with("test")
        || name.starts_with("Test")
        || p.split('/').any(|s| {
            s == "tests"
                || s == "test"
                || s == "__tests__"
                || s.starts_with("test_")
                || s.contains(".test.")
                || s.contains(".spec.")
        })
}

fn dist(xs: &[f64]) -> Dist {
    if xs.is_empty() {
        return Dist::default();
    }
    let mut s = xs.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len() as f64;
    let sum: f64 = s.iter().sum();
    let gini = if sum == 0.0 {
        0.0
    } else {
        s.iter()
            .enumerate()
            .map(|(i, v)| (2.0 * (i as f64 + 1.0) - n - 1.0) * v)
            .sum::<f64>()
            / (n * sum)
    };
    Dist {
        mean: sum / n,
        p90: s[((s.len() - 1) as f64 * 0.9).round() as usize],
        max: s[s.len() - 1],
        gini,
    }
}

/// Maps import strings to file indices by suffix-matching normalised path keys.
fn resolve_imports(files: &[ParsedFile]) -> Vec<BTreeSet<usize>> {
    let mut keys: Vec<(String, usize)> = vec![];
    for (i, f) in files.iter().enumerate() {
        let p = f.path.replace('\\', "/");
        let stem = p
            .rsplit_once('.')
            .map_or(p.as_str(), |(s, _)| s)
            .to_string();
        let leaf = stem.rsplit('/').next().unwrap_or("");
        if matches!(leaf, "__init__" | "mod" | "index" | "lib" | "main") && stem.contains('/') {
            keys.push((
                stem.rsplit_once('/')
                    .map_or(String::new(), |(d, _)| d.to_string()),
                i,
            ));
        }
        keys.push((stem, i));
    }
    files
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let mut out = BTreeSet::new();
            for m in &f.imports {
                let norm = m.replace("::", "/").replace(['.', '\\'], "/");
                let mut segs: Vec<&str> = norm
                    .split('/')
                    .filter(|s| {
                        !s.is_empty()
                            && !matches!(*s, "crate" | "self" | "super" | "" | "std" | "core")
                    })
                    .collect();
                while !segs.is_empty() {
                    let want = segs.join("/");
                    let hits: Vec<usize> = keys
                        .iter()
                        .filter(|(k, j)| {
                            *j != i && (k == &want || k.ends_with(&format!("/{want}")))
                        })
                        .map(|(_, j)| *j)
                        .collect();
                    if !hits.is_empty() {
                        if hits.len() <= MAX_IMPORT_MATCHES {
                            out.extend(hits);
                        }
                        break;
                    }
                    segs.pop();
                }
            }
            out
        })
        .collect()
}

fn spectrum(n: usize, edges: &BTreeSet<(usize, usize)>) -> Spectrum {
    if n == 0 {
        return Spectrum::default();
    }
    let mut deg = vec![0usize; n];
    for (a, b) in edges {
        deg[*a] += 1;
        deg[*b] += 1;
    }
    let (keep, truncated): (Vec<usize>, bool) = if n > SPECTRAL_CAP {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|i| std::cmp::Reverse(deg[*i]));
        order.truncate(SPECTRAL_CAP);
        order.sort_unstable();
        (order, true)
    } else {
        ((0..n).collect(), false)
    };
    let index: HashMap<usize, usize> = keep.iter().enumerate().map(|(i, k)| (*k, i)).collect();
    let m = keep.len();
    let mut adj = DMatrix::<f64>::zeros(m, m);
    let mut parent: Vec<usize> = (0..m).collect();
    let mut n_edges = 0;
    for (a, b) in edges {
        if let (Some(&i), Some(&j)) = (index.get(a), index.get(b)) {
            adj[(i, j)] = 1.0;
            adj[(j, i)] = 1.0;
            n_edges += 1;
            let (ri, rj) = (root(&mut parent, i), root(&mut parent, j));
            parent[ri] = rj;
        }
    }
    let laplacian = |idx: &[usize]| -> DMatrix<f64> {
        let d: Vec<f64> = idx
            .iter()
            .map(|i| idx.iter().map(|j| adj[(*i, *j)]).sum::<f64>())
            .collect();
        DMatrix::from_fn(idx.len(), idx.len(), |a, b| {
            let off = if d[a] > 0.0 && d[b] > 0.0 {
                adj[(idx[a], idx[b])] / (d[a] * d[b]).sqrt()
            } else {
                0.0
            };
            f64::from(u8::from(a == b && d[a] > 0.0)) - off
        })
    };
    let eig = |idx: &[usize]| -> Vec<f64> {
        let mut v: Vec<f64> = laplacian(idx)
            .symmetric_eigen()
            .eigenvalues
            .iter()
            .map(|x| x.max(0.0))
            .collect();
        v.sort_by(f64::total_cmp);
        v
    };
    let mut comps: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..m {
        let r = root(&mut parent, i);
        comps.entry(r).or_default().push(i);
    }
    let largest = comps
        .values()
        .max_by_key(|c| (c.len(), std::cmp::Reverse(c[0])))
        .expect("at least one node");
    let all: Vec<usize> = (0..m).collect();
    let ev = eig(&all);
    let big = eig(largest);
    let mean = ev.iter().sum::<f64>() / m as f64;
    Spectrum {
        nodes: m,
        edges: n_edges,
        components: comps.len(),
        algebraic_connectivity: big.get(1).copied().unwrap_or(0.0),
        lambda_max: ev.last().copied().unwrap_or(0.0),
        mean,
        std: (ev.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / m as f64).sqrt(),
        truncated,
    }
}

fn root(parent: &mut [usize], x: usize) -> usize {
    let mut r = x;
    while parent[r] != r {
        r = parent[r];
    }
    let mut c = x;
    while parent[c] != r {
        c = std::mem::replace(&mut parent[c], r);
    }
    r
}

/// Longest simple-ish path length (cycle edges ignored) and mean depth from root symbols, iteratively.
fn call_depths(n: usize, callees: &[Vec<usize>]) -> Vec<usize> {
    let mut depth = vec![0usize; n];
    let mut state = vec![0u8; n]; // 0 new, 1 on stack, 2 done
    for s in 0..n {
        if state[s] != 0 {
            continue;
        }
        let mut stack = vec![(s, 0usize)];
        state[s] = 1;
        while let Some(&mut (v, ref mut next)) = stack.last_mut() {
            if let Some(&c) = callees[v].get(*next) {
                *next += 1;
                if state[c] == 0 {
                    state[c] = 1;
                    stack.push((c, 0));
                }
            } else {
                depth[v] = callees[v]
                    .iter()
                    .filter(|c| state[**c] == 2)
                    .map(|c| depth[*c] + 1)
                    .max()
                    .unwrap_or(0);
                state[v] = 2;
                stack.pop();
            }
        }
    }
    depth
}

pub fn build(files: &[ParsedFile]) -> Topology {
    let mut symbols = vec![];
    let mut sym_of: HashMap<(usize, usize), usize> = HashMap::new();
    for (fi, f) in files.iter().enumerate() {
        for (gi, g) in f
            .funcs
            .iter()
            .enumerate()
            .filter(|(_, g)| !g.name.starts_with('<'))
        {
            sym_of.insert((fi, gi), symbols.len());
            symbols.push(Symbol {
                file_idx: fi,
                func_idx: gi,
                name: g.name.clone(),
                path: f.path.clone(),
                line: g.start_line,
                exempt: is_exempt(&g.name, &f.path),
                exported: g.exported,
            });
        }
    }
    let mut by_name: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, s) in symbols.iter().enumerate() {
        by_name.entry(last_segment(&s.name)).or_default().push(i);
    }
    let resolve = |from_file: usize, callee: &str| -> Vec<usize> {
        let Some(c) = by_name.get(last_segment(callee)) else {
            return vec![];
        };
        let same: Vec<usize> = c
            .iter()
            .copied()
            .filter(|s| symbols[*s].file_idx == from_file)
            .collect();
        let pick = if same.is_empty() { c.clone() } else { same };
        if pick.len() > MAX_AMBIGUITY {
            vec![]
        } else {
            pick
        }
    };

    let n = symbols.len();
    let mut callees: Vec<Vec<usize>> = vec![vec![]; n];
    let mut module_level_in = vec![0u32; n];
    let mut file_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    for (i, s) in symbols.iter().enumerate() {
        let mut targets: BTreeSet<usize> = BTreeSet::new();
        for c in &files[s.file_idx].funcs[s.func_idx].callees {
            targets.extend(resolve(s.file_idx, c).into_iter().filter(|t| *t != i));
        }
        for t in &targets {
            if symbols[*t].file_idx != s.file_idx {
                file_edges.insert((
                    s.file_idx.min(symbols[*t].file_idx),
                    s.file_idx.max(symbols[*t].file_idx),
                ));
            }
        }
        callees[i] = targets.into_iter().collect();
    }
    for (fi, f) in files.iter().enumerate() {
        for c in &f.module_callees {
            for t in resolve(fi, c) {
                module_level_in[t] += 1;
            }
        }
    }
    for (i, imps) in resolve_imports(files).into_iter().enumerate() {
        for j in imps {
            file_edges.insert((i.min(j), i.max(j)));
        }
    }

    let mut fan_in = module_level_in;
    let mut fan_out = vec![0u32; n];
    for (i, cs) in callees.iter().enumerate() {
        fan_out[i] = cs.len() as u32;
        for c in cs {
            fan_in[*c] += 1;
        }
    }
    let orphan: Vec<bool> = (0..n)
        .map(|i| fan_in[i] == 0 && !symbols[i].exempt && !symbols[i].exported)
        .collect();
    let internal = |i: usize| !symbols[i].exempt && !symbols[i].exported;

    let mut per_file = vec![FileTopology::default(); files.len()];
    for (i, s) in symbols.iter().enumerate() {
        let t = &mut per_file[s.file_idx];
        t.fan_in += fan_in[i];
        t.fan_out += fan_out[i];
        t.internal_symbols += usize::from(internal(i));
        t.orphans += usize::from(orphan[i]);
    }
    for t in &mut per_file {
        t.orphan_ratio = if t.internal_symbols == 0 {
            0.0
        } else {
            t.orphans as f64 / t.internal_symbols as f64
        };
    }

    let depth = call_depths(n, &callees);
    let roots: Vec<usize> = (0..n).filter(|i| fan_in[*i] == 0).collect();
    let n_internal = (0..n).filter(|i| internal(*i)).count();
    let summary = TopologySummary {
        symbols: n,
        call_edges: callees.iter().map(Vec::len).sum(),
        fan_in: dist(&fan_in.iter().map(|v| f64::from(*v)).collect::<Vec<_>>()),
        fan_out: dist(&fan_out.iter().map(|v| f64::from(*v)).collect::<Vec<_>>()),
        max_call_depth: depth.iter().copied().max().unwrap_or(0),
        mean_root_depth: if roots.is_empty() {
            0.0
        } else {
            roots.iter().map(|r| depth[*r] as f64).sum::<f64>() / roots.len() as f64
        },
        orphan_ratio: if n_internal == 0 {
            0.0
        } else {
            orphan.iter().filter(|o| **o).count() as f64 / n_internal as f64
        },
        spectrum: spectrum(files.len(), &file_edges),
    };
    Topology {
        symbols,
        fan_in,
        fan_out,
        orphan,
        per_file,
        summary,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use repolens_core_parser::{Lang, parse};

    fn pf(path: &str, src: &str) -> ParsedFile {
        parse(Lang::Python, path, src.to_string()).unwrap()
    }

    #[test]
    fn orphans_depth_and_cross_file_edges() {
        let files = vec![
            pf(
                "app/main.py",
                "from app import util\n\ndef main():\n    return _step()\n\ndef _step():\n    return util.helper()\n\ndef _unused():\n    return 1\n",
            ),
            pf(
                "app/util.py",
                "def helper():\n    return _inner()\n\ndef _inner():\n    return 2\n",
            ),
        ];
        let t = build(&files);
        let name = |i: usize| t.symbols[i].name.as_str();
        let orphans: Vec<&str> = (0..t.symbols.len())
            .filter(|i| t.orphan[*i])
            .map(name)
            .collect();
        assert_eq!(orphans, ["_unused"]);
        assert_eq!(t.summary.max_call_depth, 3); // main -> _step -> helper -> _inner
        assert_eq!(t.summary.spectrum.components, 1);
        assert!(t.summary.spectrum.algebraic_connectivity > 0.0);
        assert!((t.summary.orphan_ratio - 1.0 / 3.0).abs() < 1e-12); // internal symbols: _step, _unused, _inner (helper is exported)
    }

    #[test]
    fn spectrum_of_path_and_disconnected_graphs() {
        let path: BTreeSet<_> = [(0, 1), (1, 2)].into_iter().collect();
        let s = spectrum(3, &path);
        assert!(
            (s.algebraic_connectivity - 1.0).abs() < 1e-9 && (s.lambda_max - 2.0).abs() < 1e-9,
            "{s:?}"
        ); // eigenvalues 0, 1, 2
        let split: BTreeSet<_> = [(0, 1)].into_iter().collect();
        assert_eq!(spectrum(3, &split).components, 2);
        assert_eq!(spectrum(0, &BTreeSet::new()).nodes, 0);
    }

    #[test]
    fn recursion_is_not_a_caller_and_cycles_terminate() {
        let t = build(&[pf(
            "a.py",
            "def _a():\n    return _b()\n\ndef _b():\n    return _a()\n\ndef _r():\n    return _r()\n",
        )]);
        assert_eq!(t.orphan, [false, false, true]);
    }
}
