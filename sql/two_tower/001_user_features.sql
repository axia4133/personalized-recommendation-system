-- Independent user-tower inputs. All aggregates already use frozen history.
WITH genre_preferences AS (
    SELECT user_id,jsonb_object_agg(genre,centered_affinity) AS affinities
    FROM {feature_schema}.user_genre_features WHERE user_id=ANY(%(ids)s)
    GROUP BY user_id
)
SELECT u.user_id,
       LN(1.0+u.rating_count),u.mean_rating,u.rating_stddev,
       LN(1.0+u.recent_rating_count),LN(1.0+u.days_since_last_rating),
       LN(1.0+u.ratings_per_active_day),h.known_genre_history_fraction,
       COALESCE(g.affinities,jsonb_build_object())
FROM {feature_schema}.user_features u
JOIN {feature_schema}.user_history_features h USING (user_id)
LEFT JOIN genre_preferences g USING (user_id)
WHERE u.user_id=ANY(%(ids)s) ORDER BY u.user_id;
