-- Initial fitting budget: pre-2020, never validation/test observations.
SELECT user_id,movie_id FROM {dataset_schema}.training_observations
WHERE rating >= %(threshold)s ORDER BY user_id,movie_id;
