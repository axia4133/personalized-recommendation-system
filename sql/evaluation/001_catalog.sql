-- Full historical catalog, including movies with no positive ratings.
WITH positive_counts AS (
    SELECT movie_id, COUNT(*) AS positive_count
    FROM {feature_schema}.history_ratings WHERE rating >= %(threshold)s
    GROUP BY movie_id
)
SELECT c.movie_id, COALESCE(p.positive_count, 0), c.prior_rating_count
FROM {dataset_schema}.candidate_catalog c
LEFT JOIN positive_counts p USING (movie_id)
WHERE c.split=%(split)s ORDER BY c.movie_id;
