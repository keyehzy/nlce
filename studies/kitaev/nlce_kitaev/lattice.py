"""The honeycomb as a brick wall, and the finite patches expanded on.

A honeycomb is a square grid with every second vertical edge removed, which is
much easier to index than two sublattices and three basis vectors: sites are
integer pairs, the vertical edge (x, y)-(x, y+1) exists when x + y is even, and
the horizontal edge (x, y)-(x+1, y) always does.  Every site then has degree
three in the bulk, and the faces are six-sided.

The link types are what the model cares about, and they are fixed by two rules:

    vertical                    z
    (x, y)-(x+1, y)             x if x + y is even, else y

Both are needed.  The first gives every site exactly one z-link, so the strong
coupling dimerises the lattice cleanly.  The second is the one that is easy to
get wrong: assigning horizontal types by column alone also gives every site one
link of each type, but then the types run z, a, b, z, b, a around a face
instead of the honeycomb's z, x, y, z, x, y, and the face is not a hexagon of
the Kitaev model at all.  `test_lattice.py` pins the cycle.

A patch is a set of faces plus whatever sites are needed to complete every
z-dimer, because a dangling half-dimer would leave a site whose unperturbed
energy does not lock -- the degenerate manifold would not be the one the limit
is about.  Completing them is why a one-face patch is eight sites rather than
six.
"""

TYPES = ("x", "y", "z")


def z_partner(site):
    """The other end of the z-link at `site`."""
    x, y = site
    return (x, y + 1) if (x + y) % 2 == 0 else (x, y - 1)


def horizontal_type(site):
    """The type of the link from `site` to its right-hand neighbour."""
    x, y = site
    return "x" if (x + y) % 2 == 0 else "y"


def face_ring(face):
    """The six sites of one face, in cyclic order."""
    x0, y = face
    return [(x0, y), (x0 + 1, y), (x0 + 2, y),
            (x0 + 2, y + 1), (x0 + 1, y + 1), (x0, y + 1)]


def face_edges(face):
    """The six ((site, site), type) edges of one face, in cyclic order."""
    ring = face_ring(face)
    out = []
    for a in range(6):
        s, t = ring[a], ring[(a + 1) % 6]
        if s[1] == t[1]:
            typ = horizontal_type(min(s, t))
        else:
            typ = "z"
        out.append(((s, t), typ))
    return out


class Patch:
    """A finite piece of honeycomb: sites, typed links, z-dimers and faces.

    `faces` are the lower-left corners of the bricks to include; the corner of
    a face must have x + y even, since that is where a vertical edge starts.
    Sites are numbered in reading order from the bottom row up, and the dimers
    -- the effective spins the expansion produces operators on -- are numbered
    in the order of their site pairs.  Both orders are what the Pauli strings
    printed by the reports are indexed by, so `render` prints them.
    """

    def __init__(self, faces, name=None):
        self.name = name
        self.faces = [(int(x), int(y)) for x, y in faces]
        if not self.faces:
            raise ValueError("a patch needs at least one face")
        for x0, y in self.faces:
            if (x0 + y) % 2:
                raise ValueError(
                    "face corner (%d, %d) has no vertical edge: a face corner "
                    "needs x + y even" % (x0, y))

        coords = set()
        for f in self.faces:
            coords.update(face_ring(f))
        for s in list(coords):
            coords.add(z_partner(s))
        self.sites = sorted(coords, key=lambda s: (s[1], s[0]))
        self.index = {s: i for i, s in enumerate(self.sites)}

        self.links = {t: [] for t in TYPES}
        for s in self.sites:
            x, y = s
            right = (x + 1, y)
            if right in self.index:
                self.links[horizontal_type(s)].append(
                    (self.index[s], self.index[right]))
            up = (x, y + 1)
            if (x + y) % 2 == 0 and up in self.index:
                self.links["z"].append((self.index[s], self.index[up]))

        self.dimers = sorted(
            {tuple(sorted((self.index[s], self.index[z_partner(s)])))
             for s in self.sites})
        if len(self.dimers) * 2 != len(self.sites):
            raise ValueError("the z-dimers do not cover the patch")
        self.dimer_of = {}
        for p, (i, j) in enumerate(self.dimers):
            self.dimer_of[i] = self.dimer_of[j] = p

    @property
    def L(self):
        return len(self.sites)

    @property
    def n_spins(self):
        """The number of effective spins, one per z-dimer."""
        return len(self.dimers)

    def flux(self, face):
        """W_p as {site: pauli letter}: the outgoing link type at each corner.

        Kitaev's conserved hexagon operator is the product over the six sites
        of the Pauli whose axis is the link *leaving* the hexagon there, and
        that is what makes it commute with every term of H: on a link inside
        the hexagon both ends carry a Pauli differing from the link type, and
        the two anticommutations cancel; on a link leaving it, one end carries
        the matching Pauli and commutes outright.
        """
        used = {s: set() for s in face_ring(face)}
        for (s, t), typ in face_edges(face):
            used[s].add(typ)
            used[t].add(typ)
        return {self.index[s]: (set(TYPES) - u).pop() for s, u in used.items()}

    def face_dimers(self, face):
        """The four effective spins a face acts on, in ascending order."""
        return sorted({self.dimer_of[self.index[s]] for s in face_ring(face)})

    def render(self):
        """The patch as ASCII, with the effective-spin index on each z-link."""
        xs = [x for x, _ in self.sites]
        ys = [y for _, y in self.sites]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        step = 6
        width = step * (x1 - x0) + 6
        lines = []
        for y in range(y1, y0 - 1, -1):
            row = [" "] * width
            for x in range(x0, x1 + 1):
                if (x, y) not in self.index:
                    continue
                col = step * (x - x0)
                row[col] = "o"
                if (x + 1, y) in self.index:
                    for k, ch in enumerate("--%s--" % horizontal_type((x, y))):
                        row[col + 1 + k] = ch
            lines.append("".join(row).rstrip())
            if y == y0:
                continue
            row = [" "] * width
            for x in range(x0, x1 + 1):
                if (x + y - 1) % 2 or (x, y) not in self.index:
                    continue
                if (x, y - 1) not in self.index:
                    continue
                col = step * (x - x0)
                label = "|%d" % self.dimer_of[self.index[(x, y)]]
                for k, ch in enumerate(label):
                    row[col + k] = ch
            lines.append("".join(row).rstrip())
        return "\n".join(lines)

    def describe(self):
        return ("%s: %d face%s, %d sites, %d effective spins (%d x-links, "
                "%d y-links, %d z-links)"
                % (self.name or "patch", len(self.faces),
                   "" if len(self.faces) == 1 else "s", self.L,
                   self.n_spins, len(self.links["x"]), len(self.links["y"]),
                   len(self.links["z"])))


#: the patches the study reports on.  One face is the smallest thing that
#: contains a whole hexagon and so the smallest that can produce a plaquette
#: term at all; the two-face patches are what shows the fourth-order answer is
#: a sum over faces rather than a property of an isolated one, and they differ
#: in whether the faces are stacked or side by side, hence in how many
#: effective spins the two plaquettes share.
PATCHES = {
    "plaquette": Patch([(0, 0)], "plaquette"),
    "stack": Patch([(0, 0), (1, 1)], "stack"),
    "row": Patch([(0, 0), (2, 0)], "row"),
}
