class Ring:
    """Fixed-size overwrite-oldest buffer."""

    def __init__(self, n):
        self.buf = [None] * n
        self.head = 0
        self.size = 0

    def push(self, x):
        self.buf[(self.head + self.size) % len(self.buf)] = x
        if self.size == len(self.buf):
            self.head = (self.head + 1) % len(self.buf)  # full: drop oldest
        else:
            self.size += 1

    def pop(self):
        if not self.size:
            raise IndexError("empty")
        x = self.buf[self.head]
        self.head = (self.head + 1) % len(self.buf)
        self.size -= 1
        return x

    def window(self, k):
        out = []
        for i in range(min(k, self.size)):
            out.append(self.buf[(self.head + self.size - 1 - i) % len(self.buf)])
        return out[::-1]
