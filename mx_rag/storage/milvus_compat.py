"""Capability checks for the supported PyMilvus 2.5 client."""


def is_milvus_lite_client(client) -> bool:
    # PyMilvus 2.5 uses the original .db filename as the Lite connection alias.
    # Unlike is_self_hosted, this does not also match standalone Milvus. Do not
    # probe/open the database again: another process may hold its file lock.
    alias = getattr(client, "_using", None)
    return (isinstance(alias, str) and alias.lower().endswith(".db")
            and "://" not in alias
            and not alias.lower().startswith(("http:", "https:", "tcp:", "grpc:", "unix:")))
