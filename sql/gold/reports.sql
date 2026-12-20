-- Business reporting tables (SQL equivalents of build_reports in src/gold/build.py).
-- gold.rpt_daily_store_sales
SELECT store_id, sale_date, SUM(units) AS units, ROUND(SUM(revenue), 2) AS revenue, SUM(txn_count) AS txn_count
FROM gold.daily_sales GROUP BY store_id, sale_date;

-- gold.rpt_weekly_category_sales
SELECT CAST(date_trunc('week', d.sale_date) AS DATE) AS week_start, s.state_id, p.category_id,
       SUM(d.units) AS units, ROUND(SUM(d.revenue), 2) AS revenue
FROM gold.daily_sales d JOIN silver.stores s USING (store_id) JOIN silver.products p USING (product_id)
GROUP BY 1, 2, 3;

-- gold.rpt_inventory_health (last 28 days)
SELECT i.store_id, p.dept_id, ROUND(AVG(CASE WHEN i.on_hand = 0 THEN 1.0 ELSE 0.0 END), 4) AS stockout_rate_28d,
       ROUND(AVG(i.on_hand), 3) AS avg_on_hand_28d
FROM gold.inventory_daily i JOIN silver.products p USING (product_id)
WHERE i.sale_date > date_sub((SELECT max(sale_date) FROM gold.daily_sales), 28)
GROUP BY i.store_id, p.dept_id;
