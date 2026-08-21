"""Tables and figures built from stored runs.

Reports never compute physics: they load finished results through
`nlce.results` and analyse them.  Anything that takes CPU minutes belongs in
`observables`/`expansion` and should be run once and stored.
"""
