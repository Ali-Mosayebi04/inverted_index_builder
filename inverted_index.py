import os
import re
import json
from collections import defaultdict
from bintrees import RBTree
from nltk.stem import PorterStemmer


DOCS_DIR = "./docs"
OUTPUT_INDEX_FILE = "inverted_index.json"
OUTPUT_TREE_FILE = "btree_structure.txt"


STOPWORDS = {
    'a', 'an', 'the', 'and', 'or', 'in', 'on', 'at', 'is', 'it', 'of', 'for', 'to', 'with', 'as', 'by', 'this', 'that'
}

stemmer = PorterStemmer()

def normalize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def tokenize(text):
    return text.split()

def remove_stopwords(tokens):
    return [t for t in tokens if t not in STOPWORDS]

def stem_tokens(tokens):
    return [stemmer.stem(t) for t in tokens]

def preprocess(text):
    tokens = tokenize(normalize(text))
    tokens = remove_stopwords(tokens)
    tokens = stem_tokens(tokens)
    return tokens


def load_documents(directory):
    docs = {}
    if not os.path.exists(directory):
        print(f"Directory {directory} not found!")
        return docs
    for filename in os.listdir(directory):
        if filename.endswith(".txt"):
            path = os.path.join(directory, filename)
            try:
                with open(path, "r", encoding="utf-8") as f:
                    docs[filename] = f.read()
            except Exception as e:
                print(f"Error reading {filename}: {e}")
    return docs


def build_inverted_index(docs):
    index = defaultdict(set)
    for doc_id, text in docs.items():
        tokens = preprocess(text)
        for token in tokens:
            index[token].add(doc_id)
    return index


def save_index_to_file(index, filename):
    index_serializable = {term: sorted(list(postings)) for term, postings in index.items()}
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(index_serializable, f, indent=2)
    print(f"\nInverted index saved to: {filename}")


def store_in_btree(index):
    tree = RBTree()
    for term, posting in index.items():
        tree.insert(term, sorted(list(posting)))
    return tree


def print_tree_ascii(tree, output_file=None):
    lines = []

    def recursive_print(node, level=0):
        if node is None:
            return
        recursive_print(node.right, level + 1)
        lines.append("    " * level + f"{node.key} -> {node.value}")
        recursive_print(node.left, level + 1)

    recursive_print(tree._root)

    print("\nB-tree structure (ASCII view):")
    for line in lines:
        print(line)

    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print(f"\nB-tree structure saved to: {output_file}")


if __name__ == "__main__":
    docs = load_documents(DOCS_DIR)
    if not docs:
        print("No text files found in './docs'!")
        exit()

    print(f"Loaded {len(docs)} documents")

    inv = build_inverted_index(docs)
    inv_sorted = dict(sorted(inv.items(), key=lambda x: x[0]))

    btree = store_in_btree(inv_sorted)

    print("\nInverted Index (sample 10 terms):")
    for term, posting in list(inv_sorted.items())[:10]:
        print(term, posting)

    print_tree_ascii(btree, OUTPUT_TREE_FILE)

    save_index_to_file(inv_sorted, OUTPUT_INDEX_FILE)
