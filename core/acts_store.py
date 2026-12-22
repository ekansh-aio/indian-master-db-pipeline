"""
What Acts processing has already stored, and when to leave an act for later.

Storage is the record of what is done: an act with a non-empty file under processed/ is skipped.
"""
from azure.core.exceptions import ResourceNotFoundError


class Deferred(Exception):
    """The act cannot be processed properly now. Nothing is stored, so a later run tries again."""


def stored_ids(file_system_client, prefix: str) -> set:
    """
    IDs of the acts stored under prefix, in any year folder.

    A missing folder means nothing is stored. Any other listing error is raised, so a run
    never mistakes "cannot list" for "nothing there".
    """
    ids = set()
    try:
        for item in file_system_client.get_paths(path=prefix, recursive=True):
            name = item.name.rsplit("/", 1)[-1]
            # "_" files are inventories; an empty file is an interrupted upload
            if (not item.is_directory and name.endswith(".json")
                    and not name.startswith("_") and item.content_length):
                ids.add(name[:-len(".json")])
    except ResourceNotFoundError:
        return set()
    return ids
