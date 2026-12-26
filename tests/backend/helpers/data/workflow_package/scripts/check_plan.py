"""Whether the ids of a plan can be used."""


def run(values, files, out):
    ids = [entry["id"] for entry in values["entries"]]
    return None if all(one.isalnum() for one in ids) else "ids are letters and digits only"
