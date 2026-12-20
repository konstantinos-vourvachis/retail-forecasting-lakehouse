-- Dense store x product x day demand (zero-filled). SQL equivalent of src/gold/build.py (daily_sales).
-- Placeholders: {silver_sales} {silver_stores} {silver_products} {from_date} {to_date}
SELECT g.store_id, g.product_id, g.sale_date,
       CAST(COALESCE(a.units, 0) AS BIGINT)               AS units,
       ROUND(COALESCE(a.revenue, 0.0), 4)                 AS revenue,
       CAST(COALESCE(a.txn_count, 0) AS BIGINT)           AS txn_count
FROM (SELECT s.store_id, p.product_id, d.sale_date
      FROM {silver_stores} s CROSS JOIN {silver_products} p
      CROSS JOIN (SELECT explode(sequence(DATE'{from_date}', DATE'{to_date}')) AS sale_date) d) g
LEFT JOIN (SELECT store_id, product_id, txn_date AS sale_date, SUM(quantity) AS units,
                  SUM(quantity * unit_price) AS revenue, COUNT(*) AS txn_count
           FROM {silver_sales} WHERE txn_date >= DATE'{from_date}'
           GROUP BY store_id, product_id, txn_date) a
  ON a.store_id = g.store_id AND a.product_id = g.product_id AND a.sale_date = g.sale_date;
