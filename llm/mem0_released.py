"""Verbatim copy of the parts of mem0ai 1.0.0 (Apache-2.0) that the Mem0-style system uses since 23 December 2026
(decided on debugging seeds, before any test output): the update prompt DEFAULT_UPDATE_MEMORY_PROMPT
(mem0/configs/prompts.py), the function that builds the update message get_update_memory_messages (same file), and
the reply helpers remove_code_blocks and extract_json (mem0/memory/utils.py). Copied programmatically from the
installed package; llm/test_reading.py checks the SHA-256 values below, and against the package itself where it is
installed. Copied so that the real-model runs do not need the package installed.

parse_update_reply() reproduces how mem0ai 1.0.0 Memory._add_to_vector_store reads the reply: remove_code_blocks,
then json.loads of the whole reply; an empty reply or a JSON error gives no events at all (the package logs the
error and changes nothing); then for every item of reply["memory"]: skipped if its "text" is empty; ADD creates a
memory; UPDATE and DELETE look up the item's "id" exactly as given (a string "0", "1", ... of the retrieved
memories) and the item is skipped if the id is unknown; NONE changes nothing; an item that raises an error is skipped.
"""
import json
import re

MEM0_VERSION = "1.0.0"

DEFAULT_UPDATE_MEMORY_PROMPT = 'You are a smart memory manager which controls the memory of a system.\nYou can perform four operations: (1) add into the memory, (2) update the memory, (3) delete from the memory, and (4) no change.\n\nBased on the above four operations, the memory will change.\n\nCompare newly retrieved facts with the existing memory. For each new fact, decide whether to:\n- ADD: Add it to the memory as a new element\n- UPDATE: Update an existing memory element\n- DELETE: Delete an existing memory element\n- NONE: Make no change (if the fact is already present or irrelevant)\n\nThere are specific guidelines to select which operation to perform:\n\n1. **Add**: If the retrieved facts contain new information not present in the memory, then you have to add it by generating a new ID in the id field.\n- **Example**:\n    - Old Memory:\n        [\n            {\n                "id" : "0",\n                "text" : "User is a software engineer"\n            }\n        ]\n    - Retrieved facts: ["Name is John"]\n    - New Memory:\n        {\n            "memory" : [\n                {\n                    "id" : "0",\n                    "text" : "User is a software engineer",\n                    "event" : "NONE"\n                },\n                {\n                    "id" : "1",\n                    "text" : "Name is John",\n                    "event" : "ADD"\n                }\n            ]\n\n        }\n\n2. **Update**: If the retrieved facts contain information that is already present in the memory but the information is totally different, then you have to update it. \nIf the retrieved fact contains information that conveys the same thing as the elements present in the memory, then you have to keep the fact which has the most information. \nExample (a) -- if the memory contains "User likes to play cricket" and the retrieved fact is "Loves to play cricket with friends", then update the memory with the retrieved facts.\nExample (b) -- if the memory contains "Likes cheese pizza" and the retrieved fact is "Loves cheese pizza", then you do not need to update it because they convey the same information.\nIf the direction is to update the memory, then you have to update it.\nPlease keep in mind while updating you have to keep the same ID.\nPlease note to return the IDs in the output from the input IDs only and do not generate any new ID.\n- **Example**:\n    - Old Memory:\n        [\n            {\n                "id" : "0",\n                "text" : "I really like cheese pizza"\n            },\n            {\n                "id" : "1",\n                "text" : "User is a software engineer"\n            },\n            {\n                "id" : "2",\n                "text" : "User likes to play cricket"\n            }\n        ]\n    - Retrieved facts: ["Loves chicken pizza", "Loves to play cricket with friends"]\n    - New Memory:\n        {\n        "memory" : [\n                {\n                    "id" : "0",\n                    "text" : "Loves cheese and chicken pizza",\n                    "event" : "UPDATE",\n                    "old_memory" : "I really like cheese pizza"\n                },\n                {\n                    "id" : "1",\n                    "text" : "User is a software engineer",\n                    "event" : "NONE"\n                },\n                {\n                    "id" : "2",\n                    "text" : "Loves to play cricket with friends",\n                    "event" : "UPDATE",\n                    "old_memory" : "User likes to play cricket"\n                }\n            ]\n        }\n\n\n3. **Delete**: If the retrieved facts contain information that contradicts the information present in the memory, then you have to delete it. Or if the direction is to delete the memory, then you have to delete it.\nPlease note to return the IDs in the output from the input IDs only and do not generate any new ID.\n- **Example**:\n    - Old Memory:\n        [\n            {\n                "id" : "0",\n                "text" : "Name is John"\n            },\n            {\n                "id" : "1",\n                "text" : "Loves cheese pizza"\n            }\n        ]\n    - Retrieved facts: ["Dislikes cheese pizza"]\n    - New Memory:\n        {\n        "memory" : [\n                {\n                    "id" : "0",\n                    "text" : "Name is John",\n                    "event" : "NONE"\n                },\n                {\n                    "id" : "1",\n                    "text" : "Loves cheese pizza",\n                    "event" : "DELETE"\n                }\n        ]\n        }\n\n4. **No Change**: If the retrieved facts contain information that is already present in the memory, then you do not need to make any changes.\n- **Example**:\n    - Old Memory:\n        [\n            {\n                "id" : "0",\n                "text" : "Name is John"\n            },\n            {\n                "id" : "1",\n                "text" : "Loves cheese pizza"\n            }\n        ]\n    - Retrieved facts: ["Name is John"]\n    - New Memory:\n        {\n        "memory" : [\n                {\n                    "id" : "0",\n                    "text" : "Name is John",\n                    "event" : "NONE"\n                },\n                {\n                    "id" : "1",\n                    "text" : "Loves cheese pizza",\n                    "event" : "NONE"\n                }\n            ]\n        }\n'


def remove_code_blocks(content: str) -> str:
    """
    Removes enclosing code block markers ```[language] and ``` from a given string.

    Remarks:
    - The function uses a regex pattern to match code blocks that may start with ``` followed by an optional language tag (letters or numbers) and end with ```.
    - If a code block is detected, it returns only the inner content, stripping out the markers.
    - If no code block markers are found, the original content is returned as-is.
    """
    pattern = r"^```[a-zA-Z0-9]*\n([\s\S]*?)\n```$"
    match = re.match(pattern, content.strip())
    match_res=match.group(1).strip() if match else content.strip()
    return re.sub(r"<think>.*?</think>", "", match_res, flags=re.DOTALL).strip()


def extract_json(text):
    """
    Extracts JSON content from a string, removing enclosing triple backticks and optional 'json' tag if present.
    If no code block is found, returns the text as-is.
    """
    text = text.strip()
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if match:
        json_str = match.group(1)
    else:
        json_str = text  # assume it's raw JSON
    return json_str


def get_update_memory_messages(retrieved_old_memory_dict, response_content, custom_update_memory_prompt=None):
    if custom_update_memory_prompt is None:
        global DEFAULT_UPDATE_MEMORY_PROMPT
        custom_update_memory_prompt = DEFAULT_UPDATE_MEMORY_PROMPT


    if retrieved_old_memory_dict:
        current_memory_part = f"""
    Below is the current content of my memory which I have collected till now. You have to update it in the following format only:

    ```
    {retrieved_old_memory_dict}
    ```

    """
    else:
        current_memory_part = """
    Current memory is empty.

    """

    return f"""{custom_update_memory_prompt}

    {current_memory_part}

    The new retrieved facts are mentioned in the triple backticks. You have to analyze the new retrieved facts and determine whether these facts should be added, updated, or deleted in the memory.

    ```
    {response_content}
    ```

    You must return your response in the following JSON structure only:

    {{
        "memory" : [
            {{
                "id" : "<ID of the memory>",                # Use existing ID for updates/deletes, or new ID for additions
                "text" : "<Content of the memory>",         # Content of the memory
                "event" : "<Operation to be performed>",    # Must be "ADD", "UPDATE", "DELETE", or "NONE"
                "old_memory" : "<Old memory content>"       # Required only if the event is "UPDATE"
            }},
            ...
        ]
    }}

    Follow the instruction mentioned below:
    - Do not return anything from the custom few shot prompts provided above.
    - If the current memory is empty, then you have to add the new retrieved facts to the memory.
    - You should return the updated memory in only JSON format as shown below. The memory key should be the same if no changes are made.
    - If there is an addition, generate a new key and add the new memory corresponding to it.
    - If there is a deletion, the memory key-value pair should be removed from the memory.
    - If there is an update, the ID key should remain the same and only the value needs to be updated.

    Do not return anything except the JSON format.
    """


SHA256 = {
    "DEFAULT_UPDATE_MEMORY_PROMPT": "d68a6ef706f5477c156e69b40f55c81d9fdc17704952d679e9658da7e15749dd",
    "get_update_memory_messages": "13b02a5bb43cb9a8ac2abc3d4db4bad4fd027f7412c6e4eee0ec0273abbfb409",
    "remove_code_blocks": "301af12b891f749e1109f93a36515b41fbcab48119e416c08a4fede71019c14c",
    "extract_json": "a39325f7e8fe2080431b66eea04db3d1eee3b105c15e954ab4c6d7b3d81c2d95",
}


def parse_update_reply(reply, n_retrieved):
    """Events of an update reply as mem0ai 1.0.0 applies them. Returns (events, malformed, error): events is a list
    of (event, text, index) with index the position of the retrieved memory (None for ADD); malformed is True when
    the reply gives no usable JSON (no events, as in the package)."""
    try:
        if not reply or not reply.strip():
            return [], True, "empty reply"
        data = json.loads(remove_code_blocks(reply))
    except Exception as e:
        return [], True, f"{type(e).__name__}: {str(e)[:200]}"
    mapping = {str(i): i for i in range(n_retrieved)}
    events = []
    try:
        items = data.get("memory", [])
        for resp in items:
            try:
                text = resp.get("text")
                if not text:
                    continue
                ev = resp.get("event")
                if ev == "ADD":
                    events.append(("ADD", text, None))
                elif ev in ("UPDATE", "DELETE"):
                    events.append((ev, text, mapping[resp.get("id")]))
                elif ev == "NONE":
                    pass
            except Exception:
                continue
    except Exception as e:
        return events, False, f"{type(e).__name__}: {str(e)[:200]}"
    return events, False, None
