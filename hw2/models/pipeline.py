from collections import Counter
import random
import numpy as np
from scipy.sparse import csr_matrix, diags
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from scipy.linalg import solve

SEED = 42
M = 40
ANCHORS = 8


def item_pagerank(cooccurrence, neighbors=20, damping=.8, steps=8):
    """Personalized PageRank on the item co-interaction graph."""
    graph = cooccurrence.copy()
    np.fill_diagonal(graph, 0)
    k = min(neighbors, graph.shape[1])
    cols = np.argsort(-graph, axis=1, kind="stable")[:, :k]
    rows = np.repeat(np.arange(len(graph)), k)
    weights = graph[np.arange(len(graph))[:, None], cols].ravel()
    adjacency = csr_matrix((weights, (rows, cols.ravel())), shape=graph.shape)
    adjacency.eliminate_zeros()
    sums = np.asarray(adjacency.sum(axis=1)).ravel()
    inv = np.divide(1., sums, out=np.zeros_like(sums), where=sums > 0)
    adjacency = diags(inv) @ adjacency
    restart = np.eye(len(graph), dtype=np.float32)
    rank = restart.copy()
    for _ in range(steps):
        rank = (1 - damping) * restart + damping * (adjacency.T @ rank.T).T
    np.fill_diagonal(rank, 0)
    maximum = rank.max(axis=1, keepdims=True)
    return np.divide(rank, maximum, out=np.zeros_like(rank), where=maximum > 0)


def implicit_als(x, factors=16, iterations=8, alpha=20., reg=.1):
    """Implicit ALS with confidence 1 + alpha for observed positives."""
    rng = np.random.default_rng(SEED)
    items = rng.normal(0, .01, (x.shape[1], factors)).astype('float32')
    users = np.zeros((x.shape[0], factors), dtype='float32')
    def update(interactions, fixed):
        gram = fixed.T @ fixed + reg * np.eye(factors, dtype='float32')
        result = np.zeros((interactions.shape[0], factors), dtype='float32')
        for r in range(interactions.shape[0]):
            idx = interactions.indices[interactions.indptr[r]:interactions.indptr[r+1]]
            if not len(idx):
                continue
            v = fixed[idx]
            result[r] = solve(gram + alpha * (v.T @ v),
                              (1 + alpha) * v.sum(axis=0), assume_a='pos')
        return result
    xt = x.T.tocsr()
    for _ in range(iterations):
        users = update(x, items)
        items = update(xt, users)
    return normalize(items)


def build_index(splits, meta, min_positive=3):
    counts = Counter(i for hist, _, _, _ in splits.values() for i, y in hist.items() if y == 1)
    ids = sorted(i for i, n in counts.items() if n >= min_positive and i in meta)
    index = {v: k for k, v in enumerate(ids)}
    rows, cols = [], []
    for r, (hist, _, _, _) in enumerate(splits.values()):
        for i, y in hist.items():
            if y == 1 and i in index:
                rows.append(r)
                cols.append(index[i])
    x = csr_matrix((np.ones(len(rows), dtype='float32'), (rows, cols)),
                   shape=(len(splits), len(ids)))
    item_vectors = normalize(x.T.tocsr())
    cooccurrence = (item_vectors @ item_vectors.T).toarray()
    als_items = implicit_als(x)
    als_similarity = als_items @ als_items.T
    collab = .5 * cooccurrence + .5 * als_similarity
    texts = [meta[i] for i in ids]
    tf = TfidfVectorizer(max_features=12000, min_df=2, ngram_range=(1, 2), dtype=np.float32)
    words = tf.fit_transform(texts)
    lexical = (words @ words.T).toarray()
    titles = [t.split(' ', 1)[0] for t in texts]
    # Title tokens are supplied separately by the caller.
    svd = TruncatedSVD(n_components=min(48, words.shape[0]-1, words.shape[1]-1), random_state=SEED)
    emb = normalize(svd.fit_transform(words)).astype('float32')
    semantic = emb @ emb.T
    pagerank = item_pagerank(cooccurrence)
    return ids, index, collab, lexical, semantic, counts, pagerank


def make_lists(ids, collab, lexical, semantic, pagerank, limit=M):
    lists = []
    for i in range(len(ids)):
        score = .45 * collab[i] + .30 * np.maximum(semantic[i], 0) + .25 * pagerank[i]
        score[i] = -np.inf
        top = np.argsort(-score, kind='stable')[:limit]
        lists.append(top[score[top] > 0])
    return lists


def pair_features(i, j, collab, lexical, semantic):
    return [float(collab[i,j]), float(lexical[i,j]), float(semantic[i,j])]


def fit_relevance(ids, lists, collab, lexical, semantic, meta):
    rng = random.Random(SEED)
    train_x, train_y, val_x, val_y = [], [], [], []
    for i, candidates in enumerate(lists):
        title = set(meta[ids[i]].lower().split()[:20])
        for j in candidates:
            j = int(j)
            other = set(meta[ids[j]].lower().split()[:20])
            jac = len(title & other) / max(1, len(title | other))
            # Weak labels from lexical overlap and the text encoder.
            label = int(jac >= .15 or semantic[i,j] >= .65)
            feats = pair_features(i,j,collab,lexical,semantic) + [jac]
            if i % 5 == 0:
                val_x.append(feats); val_y.append(label)
            else:
                train_x.append(feats); train_y.append(label)
    model = LogisticRegression(max_iter=300, random_state=SEED, class_weight='balanced')
    model.fit(train_x, train_y)
    p = model.predict_proba(val_x)[:,1]
    auc = roc_auc_score(val_y, p) if len(set(val_y)) > 1 else float('nan')
    scores = []
    for i, candidates in enumerate(lists):
        features = [pair_features(i,int(j),collab,lexical,semantic) +
                    [len(set(meta[ids[i]].lower().split()[:20]) & set(meta[ids[int(j)]].lower().split()[:20])) /
                     max(1,len(set(meta[ids[i]].lower().split()[:20]) | set(meta[ids[int(j)]].lower().split()[:20])))]
                    for j in candidates]
        scores.append(dict(zip(map(int,candidates), model.predict_proba(features)[:,1])) if features else {})
    return scores, auc


def weak_label_quality(ids, lists, scores, semantic, meta, threshold):
    before, after = [], []
    for i in range(0, len(ids), 5):
        for j in lists[i]:
            j = int(j)
            a = set(meta[ids[i]].lower().split()[:20])
            b = set(meta[ids[j]].lower().split()[:20])
            label = int(len(a & b) / max(1,len(a | b)) >= .15 or semantic[i,j] >= .65)
            before.append(label)
            if scores[i][j] >= threshold:
                after.append(label)
    return {'pairs before':len(before), 'pairs after':len(after),
            'related share before':float(np.mean(before)),
            'related share after':float(np.mean(after)) if after else 0}


def anchors(hist, index, user):
    positive = sorted(index[i] for i,y in hist.items() if y == 1 and i in index)
    random.Random(str(SEED) + user).shuffle(positive)
    return positive[:ANCHORS]


def attractiveness_features(a, j, liked, rel, collab, lexical, semantic, popularity):
    others = [k for k in liked if k != a]
    affinities = [float(collab[k,j]) for k in others]
    texts = [float(semantic[k,j]) for k in others]
    return [rel, float(collab[a,j]), float(lexical[a,j]), float(semantic[a,j]),
            np.log1p(popularity[j]), max(affinities, default=0),
            float(np.mean(affinities)) if affinities else 0,
            max(texts, default=0)]


def group_examples(user, hist, labels, index, lists, scores, matrices, popularity, threshold):
    collab, lexical, semantic = matrices
    liked = [index[i] for i,y in hist.items() if y == 1 and i in index]
    for a in anchors(hist, index, user):
        group = []
        for j in lists[a]:
            j = int(j)
            item = index  # labels use original IDs, handled by caller
            rel = float(scores[a][j])
            if rel < threshold:
                continue
            feats = attractiveness_features(a,j,liked,rel,collab,lexical,semantic,popularity)
            group.append((j, rel, feats))
        yield a, group


def ndcg(labels, scores, k=10):
    labels = np.asarray(labels, dtype=float)
    if not len(labels) or not labels.sum():
        return 0.
    order = np.argsort(-np.asarray(scores), kind='stable')[:k]
    discounts = 1 / np.log2(np.arange(2, len(order)+2))
    ideal = np.sort(labels)[::-1][:k]
    return float((labels[order] @ discounts) / (ideal @ discounts))


def train_attractiveness(splits, ids, index, lists, scores, matrices, popularity, threshold):
    x, y = [], []
    for u, (hist, train, _, _) in splits.items():
        for _, group in group_examples(u,hist,train,index,lists,scores,matrices,popularity,threshold):
            for j, _, feats in group:
                if ids[j] in train:
                    x.append(feats); y.append(train[ids[j]])
    model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, l2_regularization=1,
                                           random_state=SEED)
    model.fit(x,y)
    return model, len(y), float(np.mean(y))
