from collections import defaultdict
import numpy as np
from .pipeline import anchors, group_examples, ndcg, M


def validate_groups(splits, ids, index, lists, scores, matrices, pop, threshold, model):
    rel_values, attr_values = [], []
    examples = []
    for u, (hist, train, valid, _) in splits.items():
        known = {**hist, **train}
        for a, group in group_examples(u,hist,valid,index,lists,scores,matrices,pop,threshold):
            rows = [(j,r,f,valid[ids[j]]) for j,r,f in group
                    if ids[j] in valid and ids[j] not in known]
            if len(rows) < 2 or not any(row[3] for row in rows):
                continue
            labels = [row[3] for row in rows]
            pred = model.predict_proba([row[2] for row in rows])[:,1]
            rel_values.append(ndcg(labels,[row[1] for row in rows]))
            attr_values.append(ndcg(labels,pred))
            if len(examples) < 3:
                examples.append((ids[a], [(ids[rows[t][0]], int(labels[t]), round(float(pred[t]),3))
                                           for t in np.argsort(-pred)[:5]]))
    return {'groups':len(rel_values), 'NDCG relevance':np.mean(rel_values),
            'NDCG attractiveness':np.mean(attr_values)}, examples


def evaluate(splits, ids, index, lists, scores, matrices, pop, threshold, model):
    collab, lexical, semantic = matrices
    from .pipeline import attractiveness_features
    metrics = defaultdict(list)
    lengths, before, after = [], [], []
    excluded_users = excluded_targets = eligible_targets = 0
    examples = []
    for u,(hist,train,valid,test) in splits.items():
        seen = set(hist) | set(train) | set(valid)
        targets = {i for i,y in test.items() if y == 1 and i in index and i not in seen}
        excluded_targets += sum(y == 1 for y in test.values()) - len(targets)
        if not targets:
            excluded_users += 1
            continue
        eligible_targets += len(targets)
        liked = [index[i] for i,y in hist.items() if y == 1 and i in index]
        raw, filtered = {}, {}
        for a in anchors(hist,index,u):
            kept = 0
            for j in lists[a]:
                j = int(j)
                if ids[j] in seen:
                    continue
                rel = float(scores[a][j])
                raw[j] = max(raw.get(j, 0), rel)
                if rel >= threshold:
                    kept += 1
                    feats = attractiveness_features(a,j,liked,rel,collab,lexical,semantic,pop)
                    filtered.setdefault(j, []).append(feats)
            lengths.append((len([j for j in lists[a] if ids[int(j)] not in seen]), kept))
        raw_top = sorted(raw, key=lambda j:(-raw[j],j))[:M]
        filt_top = sorted(filtered, key=lambda j:(-max(f[0] for f in filtered[j]),j))[:M]
        before.append(len({ids[j] for j in raw_top} & targets)/len(targets))
        after.append(len({ids[j] for j in filt_top} & targets)/len(targets))
        # The same candidate budget is used for both ranking variants.
        rel_order = filt_top
        flat = [f for j in filt_top for f in filtered[j]]
        predictions = model.predict_proba(flat)[:,1] if flat else []
        attr, offset = {}, 0
        for j in filt_top:
            size = len(filtered[j])
            attr[j] = float(max(predictions[offset:offset+size]))
            offset += size
        attr_order = sorted(filt_top,key=lambda j:(-attr[j],j))
        popular = sorted((j for j,i in enumerate(ids) if i not in seen),key=lambda j:(-pop[j],j))[:10]
        for name, order in [('Popularity',popular),('Relevance',rel_order),('Attractiveness',attr_order)]:
            pred = [int(ids[j] in targets) for j in order[:10]]
            discounts = 1 / np.log2(np.arange(2, len(pred)+2))
            ideal = (1 / np.log2(np.arange(2, min(10,len(targets))+2))).sum()
            metrics[name].append((float(np.dot(pred,discounts)/ideal),sum(pred)/len(targets)))
        if len(examples) < 3:
            examples.append({'user':u,'relevance':[ids[j] for j in rel_order[:5]],
                             'attractiveness':[ids[j] for j in attr_order[:5]]})
    import pandas as pd
    table = pd.DataFrame({k:np.mean(v,axis=0) for k,v in metrics.items()},
                         index=['NDCG@10','Recall@10']).T
    stats = {'users evaluated':len(next(iter(metrics.values()))), 'users excluded':excluded_users,
             'positive targets excluded':excluded_targets, 'eligible targets':eligible_targets,
             'mean list before':float(np.mean([x[0] for x in lengths])),
             'mean list after':float(np.mean([x[1] for x in lengths])),
             'Recall@M before':float(np.mean(before)), 'Recall@M after':float(np.mean(after))}
    return table, stats, examples
