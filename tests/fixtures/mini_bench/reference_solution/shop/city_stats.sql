WITH spend AS (
    SELECT c.city, c.customer_id, COALESCE(SUM(o.amount), 0) AS spent
    FROM shop.customers c
    LEFT JOIN shop.orders o ON o.customer_id = c.customer_id AND o.status = 'completed'
    GROUP BY c.city, c.customer_id
), top AS (
    SELECT city, customer_id,
           ROW_NUMBER() OVER (PARTITION BY city ORDER BY spent DESC, customer_id ASC) AS rn
    FROM spend
)
SELECT c.city,
       COUNT(DISTINCT c.customer_id) AS num_customers,
       ROUND(AVG(o.amount), 2) AS avg_completed_amount,
       MAX(t.customer_id) AS top_customer_id
FROM shop.customers c
LEFT JOIN shop.orders o ON o.customer_id = c.customer_id AND o.status = 'completed'
JOIN top t ON t.city = c.city AND t.rn = 1
GROUP BY c.city
ORDER BY c.city
