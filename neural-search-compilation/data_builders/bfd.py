"""Length-only replica of TRL _pack_bfd (truncate overflow), applied per 1000-row map batch like halo coordinated_pack."""
from collections import defaultdict, deque

class SegmentTree:
    def __init__(self, maxval):
        self.maxval = maxval
        self.tree_size = 1 << (maxval - 1).bit_length()
        self.tree = [0] * (2 * self.tree_size)
    def add(self, val):
        i = self.tree_size + val - 1
        self.tree[i] = val
        while i > 1:
            i >>= 1
            l, r = self.tree[i << 1], self.tree[(i << 1) + 1]
            self.tree[i] = l if l >= r else r
    def remove(self, val):
        i = self.tree_size + val - 1
        self.tree[i] = 0
        while i > 1:
            i >>= 1
            l, r = self.tree[i << 1], self.tree[(i << 1) + 1]
            self.tree[i] = l if l >= r else r
    def search(self, val):
        i = 1
        while i < self.tree_size:
            i = i << 1 if self.tree[i << 1] >= val else (i << 1) + 1
        return self.tree[i]

def bfd_bins(lengths, seq_length):
    lengths = [min(l, seq_length) for l in lengths if l > 0]
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])  # stable descending
    st = SegmentTree(seq_length); st.add(seq_length)
    space_to_bin = defaultdict(deque); bins = []
    for i in order:
        length = lengths[i]
        space = st.search(length)
        if space < seq_length:
            b = space_to_bin[space].popleft()
        else:
            b = {"length": 0}; bins.append(b)
        b["length"] += length
        if space < seq_length and not space_to_bin[space]:
            st.remove(space)
        space = space - length
        space_to_bin[space].append(b)
        if space > 0:
            st.add(space)
    return [b["length"] for b in bins]

def pack_batched(lengths, seq_length=8192, batch_rows=1000):
    out = []
    for s in range(0, len(lengths), batch_rows):
        out += bfd_bins(lengths[s:s + batch_rows], seq_length)
    return out
