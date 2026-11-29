-- Independent item-tower inputs; static unversioned genres are explicitly assumed.
WITH genres AS (
    SELECT movie_id,array_agg(genre ORDER BY genre) AS names
    FROM {feature_schema}.movie_genres WHERE movie_id=ANY(%(ids)s)
    GROUP BY movie_id
)
SELECT m.movie_id,
       LN(1.0+m.rating_count),m.mean_rating,m.shrunk_mean_rating,
       LN(1.0+m.recent_rating_count),LN(1.0+m.days_since_last_rating),
       LN(1.0+m.days_since_first_observed_rating),m.recent_rating_share,
       m.has_known_genres::integer,
       COALESCE(g.names,ARRAY[]::text[])
FROM {feature_schema}.movie_features m LEFT JOIN genres g USING (movie_id)
WHERE m.movie_id=ANY(%(ids)s) ORDER BY m.movie_id;
