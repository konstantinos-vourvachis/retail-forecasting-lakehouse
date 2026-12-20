-- Realised forecast accuracy: predictions joined to actuals that arrived later.
SELECT p.origin_date, p.model_version, COUNT(*) AS rows_with_actuals,
       SUM(ABS(p.prediction - d.units)) / NULLIF(SUM(d.units), 0) AS wape,
       SUM(p.prediction - d.units) / NULLIF(SUM(d.units), 0)      AS rel_bias
FROM gold.predictions p
JOIN gold.daily_sales d ON d.store_id = p.store_id AND d.product_id = p.product_id AND d.sale_date = p.target_date
GROUP BY p.origin_date, p.model_version ORDER BY p.origin_date;
