WITH expected_users AS (
    SELECT user_id, COUNT(*) AS history_count FROM {feature_schema}.history_ratings GROUP BY user_id
), expected_movies AS (
    SELECT movie_id, COUNT(*) AS prior_rating_count,
           (ROW_NUMBER() OVER (ORDER BY movie_id)-1)::integer AS movie_index
    FROM {feature_schema}.history_ratings GROUP BY movie_id
), expected_truth AS (
    SELECT split,user_id,movie_id,rating,rating_timestamp,history_count
    FROM label_events WHERE label_status='eligible_positive'
), expected_ranking AS (
    SELECT split,user_id,COUNT(*) AS positive_count,MAX(history_count) AS history_count,
           (SELECT COUNT(*) FROM candidate_catalog)-MAX(history_count) AS candidate_count
    FROM positive_truth GROUP BY split,user_id
)
SELECT jsonb_build_object(
    'missing_primary_keys', (SELECT COUNT(*) FROM
        (VALUES ('partition_metadata'),('candidate_catalog'),('label_events'),('positive_truth'),('ranking_users')) t(name)
        WHERE NOT EXISTS (SELECT 1 FROM pg_constraint c
            WHERE c.conrelid=to_regclass(t.name) AND c.contype='p')),
    'duplicate_label_pairs', (SELECT COUNT(*) FROM (
        SELECT split,user_id,movie_id FROM label_events GROUP BY split,user_id,movie_id HAVING COUNT(*)<>1) d),
    'duplicate_truth_pairs', (SELECT COUNT(*) FROM (
        SELECT split,user_id,movie_id FROM positive_truth GROUP BY split,user_id,movie_id HAVING COUNT(*)<>1) d),
    'duplicate_ranking_users', (SELECT COUNT(*) FROM (
        SELECT split,user_id FROM ranking_users GROUP BY split,user_id HAVING COUNT(*)<>1) d),
    'future_user_features', (SELECT COUNT(*) FROM {feature_schema}.user_features
        WHERE last_rating_timestamp >= %(cutoff)s),
    'future_movie_features', (SELECT COUNT(*) FROM {feature_schema}.movie_features
        WHERE last_rating_timestamp >= %(cutoff)s),
    'future_history_rows', (SELECT COUNT(*) FROM {feature_schema}.history_ratings WHERE rating_timestamp >= %(cutoff)s),
    'invalid_history_users', (SELECT COUNT(*) FROM expected_users e FULL JOIN history_user_counts u USING(user_id)
        WHERE e.history_count IS DISTINCT FROM u.history_count),
    'invalid_catalog', (SELECT COUNT(*) FROM expected_movies e FULL JOIN candidate_catalog c USING(movie_id)
        WHERE e.prior_rating_count IS DISTINCT FROM c.prior_rating_count OR e.movie_index IS DISTINCT FROM c.movie_index),
    'invalid_labels', (SELECT COUNT(*) FROM label_events l
        LEFT JOIN expected_users u USING(user_id) LEFT JOIN expected_movies m USING(movie_id)
        WHERE l.split<>%(split)s OR l.rating_timestamp < %(cutoff)s OR l.rating_timestamp >= %(label_end)s
        OR l.history_count<>COALESCE(u.history_count,0)
        OR l.is_positive IS DISTINCT FROM (l.rating >= %(positive_threshold)s)
        OR l.has_movie_history IS DISTINCT FROM (m.movie_id IS NOT NULL)
        OR l.seen_before IS DISTINCT FROM EXISTS (SELECT 1 FROM historical_pairs h WHERE h.user_id=l.user_id AND h.movie_id=l.movie_id)
        OR l.label_status<>CASE WHEN l.rating < %(positive_threshold)s THEN 'below_positive_threshold'
            WHEN COALESCE(u.history_count,0)=0 THEN 'cold_user'
            WHEN u.history_count < %(minimum_history)s THEN 'sparse_user'
            WHEN m.movie_id IS NULL THEN 'no_item_history'
            WHEN l.seen_before THEN 'already_seen' ELSE 'eligible_positive' END),
    'invalid_label_sources', (SELECT COUNT(*) FROM label_events l LEFT JOIN clean.ratings r
        ON r.user_id=l.user_id AND r.movie_id=l.movie_id
        AND r.rating_timestamp >= %(cutoff)s AND r.rating_timestamp < %(label_end)s
        WHERE r.rating IS DISTINCT FROM l.rating OR r.rating_timestamp IS DISTINCT FROM l.rating_timestamp),
    'truth_difference', (SELECT COUNT(*) FROM (
        (SELECT * FROM expected_truth EXCEPT SELECT * FROM positive_truth)
        UNION ALL (SELECT * FROM positive_truth EXCEPT SELECT * FROM expected_truth)) d),
    'ranking_difference', (SELECT COUNT(*) FROM (
        (SELECT * FROM expected_ranking EXCEPT SELECT * FROM ranking_users)
        UNION ALL (SELECT * FROM ranking_users EXCEPT SELECT * FROM expected_ranking)) d),
    'invalid_truth_candidates', (SELECT COUNT(*) FROM positive_truth t
        LEFT JOIN ranking_users u USING(split,user_id) LEFT JOIN candidate_catalog c USING(split,movie_id)
        WHERE u.user_id IS NULL OR c.movie_id IS NULL OR t.history_count < %(minimum_history)s
        OR EXISTS (SELECT 1 FROM historical_pairs h WHERE h.user_id=t.user_id AND h.movie_id=t.movie_id)),
    'invalid_ranking_history', (SELECT COUNT(*) FROM ranking_users u LEFT JOIN expected_users h USING(user_id)
        WHERE h.user_id IS NULL OR u.history_count<>h.history_count OR u.positive_count<1
        OR u.candidate_count<>(SELECT COUNT(*) FROM candidate_catalog)-h.history_count
        OR u.candidate_count<u.positive_count),
    'duplicate_history_pairs', (SELECT COUNT(*) FROM (
        SELECT user_id,movie_id FROM {feature_schema}.history_ratings GROUP BY user_id,movie_id HAVING COUNT(*)<>1) d)
);
