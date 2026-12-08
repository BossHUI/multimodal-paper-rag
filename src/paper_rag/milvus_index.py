"""Milvus collections separate embedding spaces; partitions separate evidence types."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MilvusBranch:
    collection: str
    partition: str | None

    @classmethod
    def from_config(cls, config, branch):
        index = config["index"]
        retrieval = config.get("retrieval", {})
        collections = {"text": index["collection"]}
        collections.update({key: retrieval[f"{key}_collection"] for key in ("summary", "image")
                            if f"{key}_collection" in retrieval})
        partitions = index.get("partitions", {})
        if "image" in collections and collections["image"] in (collections["text"], collections.get("summary")):
            raise ValueError("Use a separate collection for the image embedding space")
        if collections["text"] == collections.get("summary"):
            text, summary = partitions.get("text"), partitions.get("summary")
            if not text or not summary or text == summary:
                raise ValueError("A shared text/summary collection requires two distinct named partitions")
        return cls(collections[branch], partitions.get(branch))

    def prepare(self, client, dimension):
        if not client.has_collection(self.collection):
            client.create_collection(
                self.collection, dimension=dimension, id_type="string", max_length=64,
                metric_type="COSINE", consistency_level="Strong", enable_dynamic_field=True,
            )
        if self.partition:
            if not client.has_partition(self.collection, self.partition):
                client.create_partition(self.collection, self.partition)
            client.load_partitions(self.collection, [self.partition])

    def upsert(self, client, rows):
        client.upsert(self.collection, rows, partition_name=self.partition)

    def search(self, client, **parameters):
        return client.search(self.collection, partition_names=[self.partition] if self.partition else None,
                             consistency_level="Strong", **parameters)
