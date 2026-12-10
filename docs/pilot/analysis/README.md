# Analysis scripts behind the pilot results note

`lf_tail.py`, `top_marg.py`, `iib_templates.py` and `template_lightcurves.py` are the analysis
scripts behind the luminosity-tail limitation of `docs/pilot/pilot-results.md`. The session's
controller (the orchestrating model) wrote them during the session, separately from the
implementation of the note. `identified_magnifications.py` backs the note's paragraph on the
magnifications of the identified systems and was written with the note. Each script's docstring
says what it prints, which statement it backs and how to run it (from the repository root, with
`PYTHONPATH=src`). They are not part of the package and have no tests.
