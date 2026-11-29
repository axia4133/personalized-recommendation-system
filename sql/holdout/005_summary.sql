WITH per_user AS (
    SELECT user_id, MAX(history_count) AS history_count,
           BOOL_OR(is_positive) AS has_positive,
           BOOL_OR(label_status='eligible_positive') AS has_truth
    FROM label_events GROUP BY user_id
)
SELECT jsonb_build_object(
    'window_ratings', (SELECT COUNT(*) FROM label_events),
    'window_users', (SELECT COUNT(*) FROM per_user),
    'observed_positive_labels', (SELECT COUNT(*) FROM label_events WHERE is_positive),
    'window_users_with_observed_positive', (SELECT COUNT(*) FROM per_user WHERE has_positive),
    'eligible_positive_labels', (SELECT COUNT(*) FROM positive_truth),
    'ranking_users', (SELECT COUNT(*) FROM ranking_users),
    'catalog_items', (SELECT COUNT(*) FROM candidate_catalog),
    'window_cold_users', (SELECT COUNT(*) FROM per_user WHERE history_count=0),
    'window_sparse_users', (SELECT COUNT(*) FROM per_user WHERE history_count BETWEEN 1 AND %(minimum_history)s-1),
    'window_warm_users', (SELECT COUNT(*) FROM per_user WHERE history_count >= %(minimum_history)s),
    'window_warm_users_without_eligible_positive', (SELECT COUNT(*) FROM per_user
        WHERE history_count >= %(minimum_history)s AND NOT has_truth),
    'all_warm_history_users', (SELECT COUNT(*) FROM history_user_counts WHERE history_count >= %(minimum_history)s),
    'status_counts', COALESCE((SELECT jsonb_object_agg(label_status,n)
        FROM (SELECT label_status,COUNT(*) AS n FROM label_events GROUP BY label_status) s), '{{}}'::jsonb),
    'source_timeline', (SELECT jsonb_build_object(
        'total', COUNT(*),
        'before_cutoff', COUNT(*) FILTER (WHERE rating_timestamp < %(cutoff)s),
        'label_window', COUNT(*) FILTER (WHERE rating_timestamp >= %(cutoff)s AND rating_timestamp < %(label_end)s),
        'label_window_users', COUNT(DISTINCT user_id) FILTER (WHERE rating_timestamp >= %(cutoff)s AND rating_timestamp < %(label_end)s),
        'label_window_positives', COUNT(*) FILTER (WHERE rating_timestamp >= %(cutoff)s AND rating_timestamp < %(label_end)s AND rating >= %(positive_threshold)s),
        'at_or_after_label_end', COUNT(*) FILTER (WHERE rating_timestamp >= %(label_end)s),
        'at_cutoff', COUNT(*) FILTER (WHERE rating_timestamp = %(cutoff)s),
        'at_label_end', COUNT(*) FILTER (WHERE rating_timestamp = %(label_end)s)
    ) FROM clean.ratings)
);
