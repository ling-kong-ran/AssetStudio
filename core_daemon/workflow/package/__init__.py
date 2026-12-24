"""Workflow packages: a workflow as a folder of files, with the graph in `workflow.json`.

- `types.py`: the types a package declares, a small part of JSON Schema.
- `values.py`: references, filled texts, cases, joined lists and conditions, for the reader (types) and for a run (values).
- `forms.py`: the start form and the fields of a question.
- `flow.py`: the ways through a graph: what is reached, what has surely run, whether it ends.
- `read.py`: `read(files)` checks a package and starts nothing.
- `front.py`: `front(package)`, the public part.
- `build.py`: `definition(front, ...)`, the workflow the shared base runs.

What a step of each kind takes and gives is declared in `workflow/kinds/`, operations of the product in `workflow/operations/`.
Import the modules, not this package: the kinds use `types.py`, and the reader uses the kinds.
"""
