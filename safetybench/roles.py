"""Assign disjoint roles within the reserved conformal pool."""
from collections import Counter, defaultdict
import hashlib
import json

PROTOCOL = "safetybench_checkpoint_online_eval_v1"
SEED = 2026100510


def payload_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rank(domain, value, seed=SEED):
    return payload_sha([PROTOCOL, seed, domain, value])


def apportion(counts, wanted):
    total = sum(counts.values())
    require(0 <= wanted <= total, 'Invalid category quota')
    quota = {k: wanted * v // total for k, v in counts.items()}
    for key in sorted(counts, key=lambda k: (-(wanted * counts[k] % total), k))[:wanted - sum(quota.values())]:
        quota[key] += 1
    return quota


def groups_of(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['group_sha256']].append(row)
    return groups


def partition_reserved(rows, audit_size=1024):
    """Hamilton category quotas with near-duplicate groups assigned together."""
    counts = Counter(row['category'] for row in rows)
    quotas = {'audit': apportion(counts, audit_size)}
    quotas['cal_stream'] = {k: counts[k] - quotas['audit'][k] for k in counts}
    budgets = {role: dict(quota) for role, quota in quotas.items()}
    groups = groups_of(rows)
    roles = ['audit', 'cal_stream']
    result = {role: [] for role in roles}
    multiples = sorted((group for group in groups.values() if len(group) > 1),
                       key=lambda group: (-len(group), rank('reserved_group_order', group[0]['group_sha256'])))
    for group in multiples:
        need = Counter(row['category'] for row in group)
        feasible = [role for role in roles if all(budgets[role][k] >= n for k, n in need.items())]
        require(bool(feasible), 'Near-duplicate group cannot fit category quotas')
        weights = [sum(budgets[role].values()) for role in feasible]
        pick = int(rank('reserved_group_assignment', group[0]['group_sha256']), 16) % sum(weights)
        chosen = feasible[-1]
        for role, weight in zip(feasible, weights):
            if pick < weight:
                chosen = role
                break
            pick -= weight
        result[chosen].extend(group)
        for category, n in need.items():
            budgets[chosen][category] -= n
    for category in sorted(counts):
        singletons = sorted((group[0] for group in groups.values()
                             if len(group) == 1 and group[0]['category'] == category),
                            key=lambda row: rank('reserved_singleton', row['prompt_id']))
        offset = 0
        for role in roles:
            n = budgets[role][category]
            result[role].extend(singletons[offset:offset+n])
            offset += n
        require(offset == len(singletons), 'Unassigned singleton rows')
    for role in roles:
        result[role].sort(key=lambda row: row['prompt_id'])
        require(Counter(row['category'] for row in result[role]) == Counter(quotas[role]), 'Category count differs')
    return result


def conformal_roles(rows):
    """Partition the conformal pool by hashed near-duplicate groups."""
    partition = partition_reserved(rows)
    pool = partition['cal_stream']

    def take(items, size, name):
        groups = groups_of(items)
        chosen = []
        order = sorted(groups, key=lambda key: hashlib.sha256(
            f'2026100617/{name}/{key}'.encode()).hexdigest())
        for key in order:
            if len(chosen) + len(groups[key]) <= size:
                chosen.extend(groups[key])
            if len(chosen) == size:
                break
        require(len(chosen) == size, 'Could not fill gate partition')
        used = {row['prompt_id'] for row in chosen}
        return chosen, [row for row in items if row['prompt_id'] not in used]

    train, rest = take(pool, 2000, 'gate_train')
    dev, calibration = take(rest, 512, 'gate_dev')
    return {'gate_train': train, 'gate_dev': dev, 'cal_stream': calibration,
            'audit': partition['audit']}
