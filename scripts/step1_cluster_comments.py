"""
Step 1: Group similar comments together (semantic clustering).

A Reddit thread can have many comments that say the same thing in different
words. Before summarizing, we group similar comments into clusters so the model
sees one topic at a time instead of a wall of repeated opinions.

How it works:
  1. Turn each comment into a vector (a list of numbers) with a sentence model.
  2. Use agglomerative clustering to put comments with similar vectors together.

Run it on its own to see the clusters for one example thread:
    python step1_cluster_comments.py
"""

import json
import os

from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering

import config

# Load the sentence model once. It turns text into vectors.
# We use all-distilroberta-v1 because it is fast and works well.
embedder = SentenceTransformer(config.EMBEDDER_NAME)


def cluster_comments(comments, distance_threshold=config.CLUSTER_DISTANCE_THRESHOLD):
    """Group a list of comments by meaning. Returns {cluster_id: [comments]}."""
    # Easy cases first: nothing to cluster, or only one comment.
    if not comments:
        return {}
    if len(comments) == 1:
        return {0: comments}

    # Step A: turn the comments into vectors.
    embeddings = embedder.encode(comments)

    # Step B: cluster the vectors.
    # Settings from the paper: cosine distance, average linkage, max distance 0.5.
    clustering_model = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=distance_threshold,
        metric="cosine",
        linkage="average",
    )
    labels = clustering_model.fit(embeddings).labels_

    # Step C: collect comments under their cluster id.
    clusters = {}
    for index, cluster_id in enumerate(labels):
        cluster_id = int(cluster_id)  # turn numpy int into a plain python int
        clusters.setdefault(cluster_id, []).append(comments[index])
    return clusters


def load_clean_comments(thread):
    """Pull the comment text out of a thread and drop deleted or empty ones."""
    comments = [c["body"] for c in thread["comments"]]
    return [c for c in comments if c not in ["[deleted]", "[removed]"] and c.strip() != ""]


def demo_on_one_thread(thread_index=9):
    """Show clustering on a single thread from train.json, like the notebooks did."""
    train_json = os.path.join(config.RAW_DATA_DIR, "train.json")
    with open(train_json, "r") as f:
        data = json.load(f)

    thread = data["threads"][thread_index]
    print(f"Thread id: {thread['submission_id']}")
    print(f"Subreddit: {thread['subreddit']}")
    print(f"Image caption: {thread['caption']}\n")

    comments = load_clean_comments(thread)
    print(f"Found {len(comments)} valid comments.\n")

    # The first comment is usually the original poster clarifying their question,
    # so we cluster the community comments that come after it.
    community_comments = comments[1:]
    clusters = cluster_comments(community_comments)

    for cluster_id, group in clusters.items():
        print(f"Cluster {cluster_id} ({len(group)} comments):")
        for comment in group:
            preview = comment[:100] + "..." if len(comment) > 100 else comment
            print(f"  - {preview}")
        print("-" * 30)


if __name__ == "__main__":
    demo_on_one_thread()
