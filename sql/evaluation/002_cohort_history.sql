-- History inputs only. Cohort membership was fixed by Milestone 5.
-- No future item targets determine the seen mask or positive history.
SELECT u.user_id, u.candidate_count, u.history_count,
       array_agg(h.movie_id ORDER BY h.movie_id) AS seen,
       COALESCE(array_agg(h.movie_id ORDER BY h.movie_id)
           FILTER (WHERE h.rating >= %(threshold)s), ARRAY[]::integer[]) AS positive_history
FROM {dataset_schema}.ranking_users u
JOIN {feature_schema}.history_ratings h USING (user_id)
WHERE u.split=%(split)s
GROUP BY u.user_id,u.candidate_count,u.history_count ORDER BY u.user_id;
