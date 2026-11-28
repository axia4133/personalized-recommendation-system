-- Loaded for validation selection, or only after selection freeze for test.
SELECT user_id,array_agg(movie_id ORDER BY movie_id)
FROM {dataset_schema}.positive_truth WHERE split=%(split)s
GROUP BY user_id ORDER BY user_id;
