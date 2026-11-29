-- Display titles are static source metadata, not model inputs.
SELECT m.movie_id,d.title FROM {feature_schema}.movie_features m
JOIN clean.movies d USING (movie_id) ORDER BY m.movie_id;
