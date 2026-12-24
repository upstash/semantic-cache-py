import hashlib
import json
from typing import List, Optional, Sequence, Union
from upstash_vector import Index
from langchain_core.outputs.generation import Generation


class SemanticCache:
    """
    A class to represent a semantic cache using Upstash Vector Database.
    """

    def __init__(
        self,
        url: str,
        token: str,
        min_proximity: float = 0.9,
        namespace: str = "",
    ) -> None:
        """
        Initializes the SemanticCache with the given URL, token, and optional namespace.

        Args:
            url (str): The URL of the Upstash Vector database.
            token (str): The token for accessing the Upstash Vector database.
            min_proximity (float): The minimum proximity score to consider a cache hit.
            namespace (str): The namespace to logically separate data sets
            within the same index.
        """
        self.min_proximity = min_proximity
        self.namespace = namespace
        self.index = Index(url=url, token=token)

    def get(self, key: str) -> Optional[str]:
        """
        Searches the cache for the key and returns the value if it exists.

        Args:
            key (str): The key to search in the cache.

        Returns:
            Optional[str]: The value associated with the key
            if it exists and meets the proximity score; otherwise, None.
        """
        return self._get(key, None)

    def _get(self, key: str, llm_string: Optional[str]) -> Optional[str]:
        response = self._query_key(key, llm_string)
        if response is None or response.score <= self.min_proximity:
            return None
        return response.metadata["value"]

    def lookup(
        self, prompt: str, llm_string: Optional[str] = None
    ) -> Optional[List[Generation]]:
        """
        Converts the JSON string to generations and returns them.
        It is called by Langchain to check if the generations are in the cache.

        Args:
            prompt (str): The prompt to lookup in the cache.
            llm_string (Optional[str]): Optional string for LLM context.

        Returns:
            Optional[List[Generation]]:
            If response is found in the cache; otherwise, None.
        """
        result = self._get(prompt, llm_string)
        return self._loads_generations(result) if result else None

    def update(
        self,
        prompt: str,
        llm_string: Optional[str] = None,
        result: Optional[Sequence[Generation]] = None,
    ) -> None:
        """
        Converts the generations to a JSON string and stores it in the cache.
        It is called by Langchain to upload the generations to the cache.

        Args:
            prompt (str): The prompt to update in the cache.
            llm_string (Optional[str]): Optional string for LLM context.
            result: The generations to store in the cache.
        """
        value = self._dumps_generations(result)
        if llm_string is None:
            self.set(prompt, value)
            return

        metadata = {"value": value, "llm_hash": self._hash_key(llm_string)}
        self.index.upsert(
            [(self._entry_id(prompt, llm_string), prompt, metadata)], self.namespace
        )

    def set(self, key: Union[str, List[str]], value: Union[str, List[str]]) -> None:
        """
        Sets the key and value in the cache.

        Args:
            key (Union[str, List[str]]): The key or list of keys to set in the cache.
            value (Union[str, List[str]]): The value or list of values.
        """
        if isinstance(key, list) and isinstance(value, list):
            batch = [
                (
                    self._hash_key(k),
                    k,
                    {"value": v},
                )
                for k, v in zip(key, value)
            ]
            self.index.upsert(batch, self.namespace)
        else:
            self.index.upsert(
                [
                    (
                        self._hash_key(key),
                        key,
                        {"value": value},
                    )
                ],
                self.namespace,
            )

    def delete(
        self, key: Union[str, List[str]], *, llm_string: Optional[str] = None
    ) -> None:
        """
        Deletes the key from the cache.

        Args:
            key (str): The key (or keys) to delete from the cache.
            llm_string: The model settings used for the corresponding update.
        """
        keys = key if isinstance(key, list) else [key]
        ids = [self._entry_id(k, llm_string) for k in keys]
        self.index.delete(ids, namespace=self.namespace)

    def flush(self) -> None:
        """
        Resets the cache, removing all keys and values.
        """
        self.index.reset(namespace=self.namespace)

    def _entry_id(self, key: str, llm_string: Optional[str]) -> str:
        if llm_string is None:
            return self._hash_key(key)
        return "llm:" + self._hash_key(json.dumps([llm_string, key]))

    def _query_key(self, key: str, llm_string: Optional[str] = None):
        """
        Queries the cache for the key.

        Args:
            key (str): The key to query in the cache.

        Returns:
            The response from the cache query.
        """
        # Filter before ranking so a closer match from another model cannot
        # displace the best match for this one.
        scope = (
            "HAS NOT FIELD llm_hash"
            if llm_string is None
            else f"llm_hash = '{self._hash_key(llm_string)}'"
        )
        response = self.index.query(
            data=key,
            top_k=1,
            include_metadata=True,
            namespace=self.namespace,
            filter=scope,
        )
        return response[0] if response else None

    def _dumps_generations(self, generations):
        """
        Converts the generations to a JSON string.
        """

        def generation_to_dict(generation):
            if isinstance(generation, Generation):
                return {
                    "text": generation.text,
                    "generation_info": generation.generation_info,
                }
            else:
                raise TypeError(
                    f"Object of type {generation.__class__.__name__}"
                    + "is not JSON serializable"
                )

        return json.dumps([generation_to_dict(g) for g in generations])

    def _loads_generations(self, json_str):
        """
        Converts the JSON string to generations.
        """

        def dict_to_generation(d: dict) -> Generation:
            if isinstance(d, dict):
                return Generation(text=d["text"], generation_info=d["generation_info"])
            else:
                raise TypeError(
                    f"Object of type {d.__class__.__name__}"
                    + "is not a valid Generation dict"
                )

        return [dict_to_generation(d) for d in json.loads(json_str)]

    def _hash_key(self, key):
        """
        Hashes the key to generate an ID.
        """
        return hashlib.sha256(key.encode("utf-8")).hexdigest()
