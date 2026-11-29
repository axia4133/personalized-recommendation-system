-- Every pre-cutoff observed rating is seen, including low ratings.
SELECT user_id,movie_id FROM {feature_schema}.history_ratings ORDER BY user_id,movie_id;
