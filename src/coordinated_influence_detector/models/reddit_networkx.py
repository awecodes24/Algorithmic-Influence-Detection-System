"""Analyze Reddit interaction networks and PageRank centrality."""

import pandas as pd
import networkx as nx
from datetime import datetime, timezone

from coordinated_influence_detector.db import get_conn, query_dataframe
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def build_edges(topic_scoped=False):
    """Build weighted directed account edges from observed reply interactions."""
    conn = get_conn()
    relevance_join = " AND p.is_relevant = 1" if topic_scoped else ""
    parent_relevance_join = " AND parent.is_relevant = 1" if topic_scoped else ""

    comment_on_post = query_dataframe(conn, f"""
        SELECT c.account_id AS source_account_id,
               p.account_id AS target_account_id
        FROM comments c
        JOIN posts p ON c.post_id = p.id
        WHERE c.account_id != p.account_id{relevance_join}
    """)
    comment_on_post['edge_type'] = 'comment_on_post'

    reply_to_comment = query_dataframe(conn, f"""
        SELECT c.account_id AS source_account_id,
               parent.account_id AS target_account_id
        FROM comments c
        JOIN comments parent ON c.parent_id = parent.id
        WHERE c.account_id != parent.account_id{parent_relevance_join}
    """)
    reply_to_comment['edge_type'] = 'reply_to_comment'

    all_accounts = query_dataframe(
        conn,
        "SELECT id AS account_id FROM accounts",
    )
    conn.close()

    raw = pd.concat([comment_on_post, reply_to_comment], ignore_index=True)
    logger.info(
        f"Built {len(comment_on_post)} comment_on_post + "
        f"{len(reply_to_comment)} reply_to_comment raw interactions "
        f"(topic_scoped={topic_scoped})"
    )

    if len(raw) == 0:
        empty = pd.DataFrame(columns=['source_account_id', 'target_account_id', 'edge_type', 'weight'])
        return empty, all_accounts

    edges = (
        raw.groupby(['source_account_id', 'target_account_id', 'edge_type'])
        .size()
        .reset_index(name='weight')
    )
    if topic_scoped:

        edges['edge_type'] = edges['edge_type'] + '_topic_scoped'
    return edges, all_accounts

def save_edges(edges):
    conn = get_conn()
    c = conn.cursor()
    for _, row in edges.iterrows():
        c.execute("""
            INSERT INTO edges (source_account_id, target_account_id, edge_type, weight)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(source_account_id, target_account_id, edge_type) DO UPDATE SET
                weight = excluded.weight
        """, (row['source_account_id'], row['target_account_id'], row['edge_type'], float(row['weight'])))
    conn.commit()
    conn.close()
    logger.info(f"Saved {len(edges)} edges to edges table")

def run_pagerank(edges, all_accounts, topic_scoped=False):
    """Compute PageRank for whole-activity and topic-scoped interaction graphs."""
    G = nx.DiGraph()
    G.add_nodes_from(all_accounts['account_id'])

    if len(edges) > 0:
        combined = edges.groupby(['source_account_id', 'target_account_id'])['weight'].sum().reset_index()
        for _, row in combined.iterrows():
            G.add_edge(row['source_account_id'], row['target_account_id'], weight=row['weight'])

    graph_label = "topic-scoped" if topic_scoped else "whole-activity"
    logger.info(f"Graph ({graph_label}): {G.number_of_nodes()} accounts, {G.number_of_edges()} directed edges")

    if G.number_of_edges() == 0:
        raise ValueError(
            f"No interactions found for the {graph_label} graph (no comment "
            f"references an existing{' on-topic' if topic_scoped else ''} "
            f"post/comment author in this DB) -- nothing for PageRank to "
            f"run on yet. {'Try topic_scoped=False, or collect' if topic_scoped else 'Collect'} more data first."
        )

    pagerank = nx.pagerank(
        G,
        weight="weight",
    )

    weighted_in_degree = dict(
        G.in_degree(
            weight="weight",
        )
    )

    df = pd.DataFrame({
        'account_id': list(pagerank.keys()),
        'pagerank': list(pagerank.values()),
    })
    df['in_degree'] = (
        df['account_id']
        .map(weighted_in_degree)
        .fillna(0)
    )

    pr_min, pr_max = df['pagerank'].min(), df['pagerank'].max()
    if pr_max > pr_min:
        df['network_score'] = (df['pagerank'] - pr_min) / (pr_max - pr_min)
    else:
        df['network_score'] = 0.0

    return df.sort_values('network_score', ascending=False)

def save_scores(df, topic_scoped=False):
    """Persist PageRank-derived influence scores for accounts."""
    conn = get_conn()
    c = conn.cursor()
    now = datetime.now(timezone.utc).isoformat()
    score_column = 'network_score_topic_scoped' if topic_scoped else 'network_score'

    for _, row in df.iterrows():

        c.execute(f"""
            INSERT INTO scores (account_id, {score_column}, scored_at)
            VALUES (?, ?, ?)
            ON CONFLICT(account_id) DO UPDATE SET
                {score_column} = excluded.{score_column},
                scored_at = excluded.scored_at
        """, (row['account_id'], float(row['network_score']), now))

        if not topic_scoped:
            c.execute("""
                INSERT INTO communities (account_id, pagerank, centrality)
                VALUES (?, ?, ?)
                ON CONFLICT(account_id) DO UPDATE SET
                    pagerank = excluded.pagerank,
                    centrality = excluded.centrality
            """, (row['account_id'], float(row['pagerank']), float(row['in_degree'])))

    conn.commit()
    conn.close()
    logger.info(
        f"Saved {score_column} for {len(df)} accounts to scores table"
        f"{' + communities table' if not topic_scoped else ''}"
    )

def print_top_influential(df, n=20, topic_scoped=False):
    label = "TOPIC-SCOPED" if topic_scoped else "WHOLE-ACTIVITY"
    print(f"\n{'━'*60}")
    print(f"  TOP {n} MOST STRUCTURALLY INFLUENTIAL ACCOUNTS ({label})")
    print(f"{'━'*60}")
    print(f"{'account_id':<20}{'network_score':>14}{'in_degree':>12}")
    print(f"{'-'*60}")
    for _, row in df.head(n).iterrows():
        print(f"{row['account_id'][:18]:<20}{row['network_score']:>14.4f}{int(row['in_degree']):>12}")
    print(f"{'━'*60}\n")

if __name__ == "__main__":
    logger.info("Running NetworkX PageRank on real Reddit interaction data\n")

    for topic_scoped in (False, True):
        label = "topic-scoped" if topic_scoped else "whole-activity"
        try:
            edges, all_accounts = build_edges(topic_scoped=topic_scoped)
            if len(edges) > 0:
                save_edges(edges)
            df = run_pagerank(edges, all_accounts, topic_scoped=topic_scoped)
            save_scores(df, topic_scoped=topic_scoped)
            print_top_influential(df, topic_scoped=topic_scoped)
        except ValueError as e:

            logger.warning(f"Skipped {label} PageRank: {e}")

    logger.info(
        "NOTE: community_id and coordination_strength in the communities "
        "table are still empty -- this script only computes PageRank + "
        "in-degree centrality, matching what the proposal's Ch. 4.4 "
        "actually specifies. Full community detection (e.g. Louvain) "
        "would be a separate, deliberate addition on top of this, not "
        "something PageRank produces by itself.\n"
        "Compare the two runs above: if a given account's rank swings a "
        "lot between whole-activity and topic-scoped, most of its "
        "apparent influence comes from outside the specific campaign "
        "you're investigating -- worth knowing before citing its "
        "network_score as evidence of coordination within it."
    )
