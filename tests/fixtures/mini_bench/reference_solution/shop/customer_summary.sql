WITH completed AS (
    SELECT * FROM shop.orders WHERE status = 'completed'
), ranked AS (
    SELECT customer_id, order_id,
           ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY amount DESC, order_id ASC) AS rn
    FROM completed
)
SELECT c.customer_id,
       c.first_name || ' ' || c.last_name AS customer_name,
       (SELECT COUNT(*) FROM shop.orders o WHERE o.customer_id = c.customer_id) AS num_orders,
       COALESCE((SELECT ROUND(SUM(amount), 2) FROM completed o WHERE o.customer_id = c.customer_id), 0) AS total_spent,
       r.order_id AS largest_order_id,
       CASE WHEN (SELECT COUNT(*) FROM completed o WHERE o.customer_id = c.customer_id) >= 2 THEN 1 ELSE 0 END AS is_repeat_customer
FROM shop.customers c
LEFT JOIN ranked r ON r.customer_id = c.customer_id AND r.rn = 1
ORDER BY c.customer_id
