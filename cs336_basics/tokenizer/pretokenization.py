from collections import Counter
import os
from typing import BinaryIO
import regex as re
import ray
import logging



def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_tokens: list[bytes],
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    #assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break
            
            best_pos = None
            curr_token = None
            for split_special_token in split_special_tokens:
                # Find the special token in the mini chunk
                found_at = mini_chunk.find(split_special_token)

                if found_at != -1:
                    if best_pos is None:
                        best_pos = found_at
                        curr_token = split_special_token
                    elif found_at < best_pos:
                        best_pos = found_at
                        curr_token = split_special_token
                    elif found_at == best_pos and len(split_special_token) > len(curr_token):
                        raise Exception("split_special_tokens should be in size order (longest first).")
            
            if best_pos is not None:
                chunk_boundaries[bi] = initial_position + best_pos
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))



def pretokenize_string(text: str, compiled_pat, split_special_tokens):
        counts = Counter()
        split_pattern = "|".join(re.escape(t) for t in split_special_tokens) 
        split_chunk = re.split(split_pattern, text)
        for part_split_chunk in split_chunk:
            for match in compiled_pat.finditer(part_split_chunk):
                token_list = tuple[bytes](bytes([x]) for x in match.group().encode("utf-8"))
                counts[token_list] += 1
        
        return counts

def pretokenize_string_for_tokenizer(text: str, compiled_pat, split_special_tokens):
        if not split_special_tokens:
            tokens = []
            for match in compiled_pat.finditer(text):
                token_list = tuple(bytes([x]) for x in match.group().encode("utf-8"))
                tokens.append(token_list)
            return tokens

        split_special_tokens = sorted(split_special_tokens, key = len, reverse=True)
        tokens = []
        split_pattern = "(" + "|".join(re.escape(t) for t in split_special_tokens)+ ")"
        split_chunk = re.split(split_pattern, text)
        for part_split_chunk in split_chunk:
            if part_split_chunk in split_special_tokens:
                token_list = tuple(bytes([x]) for x in part_split_chunk.encode("utf-8"))
                tokens.append((b"".join(token_list),))
            else:
                for match in compiled_pat.finditer(part_split_chunk):
                    token_list = tuple(bytes([x]) for x in match.group().encode("utf-8"))
                    tokens.append(token_list)
        
        return tokens



@ray.remote
def pretokenize_chunk(file_path, start, end, compiled_pat, split_special_tokens):
    with open(file_path, "rb") as file:
        file.seek(start)
        chunk = file.read(end - start).decode("utf-8", errors="ignore")
        counts = pretokenize_string(chunk, compiled_pat, split_special_tokens)
    return counts


def pretokenize_corpus(
        file_path: str,
        num_processes: int,
        split_special_tokens: list[str]

):

    if not ray.is_initialized():
        ray.init(
            log_to_driver=False,
            logging_level=logging.ERROR,
            configure_logging=False,
            include_dashboard=False,
            ignore_reinit_error=True,
            runtime_env={"excludes": ["data/"]}
        )
    split_special_tokens.sort(key=len, reverse=True)
    special_tokens_bytes = [t.encode("utf-8") for t in split_special_tokens]
    with open(file_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_processes, special_tokens_bytes)

    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    compiled_pat = re.compile(PAT)
    pretokenized_refs = [
        pretokenize_chunk.remote(
            file_path, start, end, compiled_pat, split_special_tokens
            ) 
            for start, end in zip(boundaries[:-1], boundaries[1:])
        ]
    results = ray.get(pretokenized_refs)
    return sum(results, Counter())
        
