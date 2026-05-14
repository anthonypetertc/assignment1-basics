from collections import Counter, defaultdict
from heapq import heappush, heappop
from dataclasses import dataclass, field
import json
import regex as re
from typing import Iterator, Iterable
from cs336_basics.tokenizer.pretokenization import pretokenize_string_for_tokenizer, find_chunk_boundaries
import heapq
import ray
import logging
import numpy as np
import os

@dataclass
class HeapEntry:
    neg_count: int 
    pair: tuple[bytes, bytes] = field(compare=True) 

    def __lt__(self, other):
        if self.neg_count != other.neg_count:
            return self.neg_count < other.neg_count
    
        return self.pair > other.pair

@dataclass
class BPETrainer:
    tokenized_strings: defaultdict[tuple[bytes, ...], int]
    pair_counts: defaultdict[tuple[bytes, bytes], int] = field(default_factory=lambda: defaultdict(int))
    pair_to_word: defaultdict[tuple[bytes, bytes], set[tuple[bytes, ...]]] = field(default_factory=lambda: defaultdict(set))
    max_heap: list[HeapEntry] = field(default_factory=list)
    


def initialise_bpe_trainer(tokenized_strings):
    bpe_trainer = BPETrainer(tokenized_strings=tokenized_strings)
    for token in tokenized_strings.keys():
        for i in range(len(token)-1):
            bpe_trainer.pair_counts[(token[i], token[i+1])] += tokenized_strings[token]
            bpe_trainer.pair_to_word[(token[i], token[i+1])].add(token)

    for pair, count in bpe_trainer.pair_counts.items():
        entry = HeapEntry(neg_count=-count, pair=pair)
        heappush(bpe_trainer.max_heap, entry)
    
    return bpe_trainer


def find_merge_pair(bpe_trainer):
    merge_pair = None
    while merge_pair is None and bpe_trainer.max_heap:
        entry = heappop(bpe_trainer.max_heap)
        pair = entry.pair
        neg_count = entry.neg_count
        if bpe_trainer.pair_counts.get(pair, 0) == -neg_count and -neg_count > 0:
            merge_pair = pair
    return merge_pair


def remove_tuple_of_tokens(tuple_of_tokens, touched_pairs, bpe_trainer):
    frequency_of_tuple = bpe_trainer.tokenized_strings[tuple_of_tokens]
    del bpe_trainer.tokenized_strings[tuple_of_tokens]
    for i, token in enumerate(tuple_of_tokens):
        if i < len(tuple_of_tokens) - 1:
            next_token = tuple_of_tokens[i+1]
            bpe_trainer.pair_counts[(token, next_token)] -= frequency_of_tuple
            bpe_trainer.pair_to_word[(token, next_token)].discard(tuple_of_tokens)
            touched_pairs.add((token, next_token))
    return bpe_trainer, touched_pairs, frequency_of_tuple

def generate_new_tuple_of_tokens(tuple_of_tokens, merge_pair):
        new_list_of_tokens = []
        i = 0
        while i < len(tuple_of_tokens):
            token = tuple_of_tokens[i]
            if i < len(tuple_of_tokens)-1:
                next_token = tuple_of_tokens[i+1]
                if token == merge_pair[0] and next_token == merge_pair[1]:
                    new_list_of_tokens.append(token + next_token)
                    i += 2
                else:
                    new_list_of_tokens.append(token)
                    i += 1
            else:
                new_list_of_tokens.append(token)
                i += 1
        new_tuple_of_tokens = tuple(new_list_of_tokens)
        return new_tuple_of_tokens

def update_bpe_trainer(new_tuple_of_tokens, bpe_trainer, frequency_of_tuple, touched_pairs):
        bpe_trainer.tokenized_strings[new_tuple_of_tokens] += frequency_of_tuple
        for i in range(len(new_tuple_of_tokens)-1):
            bpe_trainer.pair_counts[(new_tuple_of_tokens[i], new_tuple_of_tokens[i+1])] += frequency_of_tuple
            bpe_trainer.pair_to_word[(new_tuple_of_tokens[i], new_tuple_of_tokens[i+1])].add(new_tuple_of_tokens)
            touched_pairs.add((new_tuple_of_tokens[i], new_tuple_of_tokens[i+1]))
        return bpe_trainer, touched_pairs

def add_to_heap(touched_pairs, bpe_trainer):
        for pair in touched_pairs:
            count = bpe_trainer.pair_counts[pair]
            if count > 0:
                entry = HeapEntry(neg_count=-count, pair=pair)
                heappush(bpe_trainer.max_heap, entry)
        
        return bpe_trainer


def apply_merge(bpe_trainer, merge_pair):
    if merge_pair is None:
        raise ValueError("merge_pair is None")

    touched_pairs = set()
    pair_to_word = bpe_trainer.pair_to_word
    for tuple_of_tokens in list(pair_to_word.get(merge_pair, set())):
        bpe_trainer, touched_pairs, frequency_of_tuple = remove_tuple_of_tokens(tuple_of_tokens, touched_pairs, bpe_trainer)
        new_tuple_of_tokens = generate_new_tuple_of_tokens(tuple_of_tokens, merge_pair)
        bpe_trainer, touched_pairs = update_bpe_trainer(new_tuple_of_tokens, bpe_trainer, frequency_of_tuple, touched_pairs)

    bpe_trainer = add_to_heap(touched_pairs, bpe_trainer)
    return bpe_trainer


def train_bpe(bpe_trainer, vocab_size, special_tokens)->(dict[int, bytes], list[tuple[bytes, bytes]]):
    vocab  = [bytes([i]) for i in range(256)]
    vocab.extend([special_token.encode("utf-8") for special_token in special_tokens])
    merges = []
    for _ in range(len(vocab), vocab_size):
        merge_pair = find_merge_pair(bpe_trainer=bpe_trainer)
        if merge_pair is None:
            break
        
        bpe_trainer = apply_merge(bpe_trainer, merge_pair)
        vocab.append(merge_pair[0] + merge_pair[1])
        merges.append(merge_pair)
    
    indexed_vocab = dict(zip(range(len(vocab)), vocab))
    return indexed_vocab, merges

class Node:
    def __init__(self, value, prev=None, next=None):
        self.value = value
        self.prev = prev
        self.next = next
        self.removed = False


class Tokenizer:
    def __init__(
        self, 
        vocab: dict[int, bytes], 
        merges: list[tuple[bytes, bytes]], 
        special_tokens: list[str] | None =None):
            self.merges = merges
            if special_tokens is None:
                special_tokens = []
            self.special_tokens = special_tokens
            inverted_vocab = {byte : num for (num, byte) in vocab.items()}
            special_tokens_bytes = [special_token.encode("utf-8") for special_token in special_tokens]
            max_index = max(list(vocab.keys()))
            for special_token_bytes in special_tokens_bytes:
                if special_token_bytes not in inverted_vocab.keys():
                    inverted_vocab[special_token_bytes] = max_index + 1
                    max_index += 1
            self.inverted_vocab = inverted_vocab
            self.vocab = {integer: byte for (byte, integer) in inverted_vocab.items()}
            self.buffer = None
            self.merge_set = {merge: loc for loc, merge in enumerate(merges)}
    
    @classmethod
    def from_files(
        cls,
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: list[str] | None = None
    ):
        with open(vocab_filepath, "r") as f:
            raw_vocab = json.load(f)
            vocab = {int(k): v.encode("utf-8") for k, v in raw_vocab.items()}
        
        with open(merges_filepath,"r") as f:
            raw_merges = json.load(f)
            merges = [(a.encode("utf-8"), b.encode("utf-8")) for a, b in raw_merges]
        
        return cls(vocab, merges, special_tokens)


    def obtain_pairs(self, pretoken):
        pairs = set()
        for i, token in enumerate(pretoken):
            if i < len(pretoken)-1:
                next_token = pretoken[i+1]
                pairs.add((token, next_token))
        return pairs
    
    def tokenize(self, pretokens: list[list[bytes]]):
        final_tokenized_string = []
        
        for pretoken_bytes in pretokens:
            if not pretoken_bytes:
                continue
                
            head = Node(pretoken_bytes[0])
            curr = head
            for i in range(1, len(pretoken_bytes)):
                new_node = Node(pretoken_bytes[i], prev=curr)
                curr.next = new_node
                curr = new_node
            
            heap = []
            counter = [0]

            def add_pair_to_heap(node_left):
                if node_left and node_left.next:
                    pair = (node_left.value, node_left.next.value)
                    if pair in self.merge_set:
                        rank = self.merge_set[pair]
                        heapq.heappush(heap, (rank, counter[0], node_left))
                        counter[0] += 1

            curr = head
            while curr and curr.next:
                add_pair_to_heap(curr)
                curr = curr.next

            while heap:
                rank, _, left = heapq.heappop(heap)
                
                if left.removed or left.next is None or left.next.removed:
                    continue
        
                current_pair = (left.value, left.next.value)
                if self.merge_set.get(current_pair) != rank:
                    continue

                right = left.next
                left.value = left.value + right.value
                
                right.removed = True
                left.next = right.next
                if right.next:
                    right.next.prev = left
                
                add_pair_to_heap(left.prev) 
                add_pair_to_heap(left)      

            curr = head
            while curr:
                if not curr.removed:
                    final_tokenized_string.append(self.inverted_vocab[curr.value])
                curr = curr.next
                
        return final_tokenized_string

    def tokenize_old(self, pretokens: list[list[bytes]]):
        final_tokenized_string = []
        for pretoken in pretokens:
            pairs = self.obtain_pairs(pretoken)
            while True:
                orders = []
                maps = {}
                for pair in pairs:
                    if pair in self.merge_set:
                        maps[self.merge_set[pair]] = pair
                        orders.append(self.merge_set[pair])

                if len(orders) == 0:
                    break
                orders = sorted(orders)
                pair = maps[orders[0]]
                pretoken = generate_new_tuple_of_tokens(pretoken, pair)
                pairs = self.obtain_pairs(pretoken)

            for token in pretoken:
                final_tokenized_string.append(self.inverted_vocab[token])
        
        return final_tokenized_string


    def encode(self, text: str) -> list[int]:
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        compiled_pat = re.compile(PAT)
        tokenized_strings = pretokenize_string_for_tokenizer(text, compiled_pat, self.special_tokens)
        final_tokenized_string = self.tokenize(tokenized_strings)
        return final_tokenized_string
    
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        buffer = ""
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        compiled_pat = re.compile(PAT)

        for chunk in iterable:
            current_text = buffer + chunk
            pretokens = pretokenize_string_for_tokenizer(current_text, compiled_pat, self.special_tokens)

            if pretokens:
                buffer_bytes = pretokens.pop()
                buffer = b"".join(buffer_bytes).decode("utf-8")
                tokens = self.tokenize(pretokens)
                for token in tokens:
                    yield token

            
            else:
                buffer = current_text
        
        if buffer:
            pretokens = pretokenize_string_for_tokenizer(buffer, compiled_pat, self.special_tokens)
            tokens = self.tokenize(pretokens)
            for token in tokens:
                yield token


    
    def decode(self, encoded_text: list[int]) -> str:
            tokens_bytes = b"".join(self.vocab[idx] for idx in encoded_text)
            return tokens_bytes.decode("utf-8", errors="replace")
            




@ray.remote
def encode_file_chunk_to_numpy(
    file_path: str, start: int, end: int, tokenizer: "Tokenizer"
) -> np.ndarray:
    with open(file_path, "rb") as f:
        f.seek(start)
        text = f.read(end - start).decode("utf-8", errors="ignore")
    tokens = tokenizer.encode(text)
    return np.array(tokens, dtype=np.uint16)


def encode_large_file_to_numpy(
    file_path: str,
    tokenizer: "Tokenizer",
    output_path: str,
) -> np.ndarray:
    num_cores = os.cpu_count() or 1

    for _ray_logger in ["ray", "ray.runtime_env", "ray._private.worker"]:
        logging.getLogger(_ray_logger).setLevel(logging.ERROR)

    if not ray.is_initialized():
        ray.init(
            num_cpus=num_cores,
            log_to_driver=False,
            logging_level=logging.ERROR,
            configure_logging=False,
            include_dashboard=False,
            ignore_reinit_error=True,
            runtime_env={},
        )

    special_tokens_bytes = sorted(
        [t.encode("utf-8") for t in tokenizer.special_tokens], key=len, reverse=True
    )
    with open(file_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_cores * 4, special_tokens_bytes)

    tokenizer_ref = ray.put(tokenizer)

    futures = [
        encode_file_chunk_to_numpy.remote(file_path, start, end, tokenizer_ref)
        for start, end in zip(boundaries[:-1], boundaries[1:])
    ]

    with open(output_path, "wb") as f_out:
        for future in futures:
            f_out.write(ray.get(future).tobytes())

    token_count = os.path.getsize(output_path) // 2
    return np.memmap(output_path, dtype=np.uint16, mode="r+", shape=(token_count,))
            
        
        
    





