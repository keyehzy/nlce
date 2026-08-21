"""The linked-cluster machinery, shared by every observable.

  cache      on-disk caches, atomic writes, worker-count policy
  clusters   the bond/site axis: enumeration and what a subcluster is
  classify   what makes two clusters the same class
  geometry   which classes occur on the lattice, how often, and which
             classes their subclusters fall into
  driver     the resumable parallel per-class perturbation theory
  cumulant   subcluster subtraction, over three value shapes
  engine     the pipeline that composes all of the above
"""
