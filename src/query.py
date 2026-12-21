import duckdb

def run_safe(sql, tables, max_rows=500):
    con = duckdb.connect()
    for name, df in tables.items():
        con.register(name, df)
    con.execute("SET enable_external_access = false")
    stmts = con.extract_statements(sql)
    if len(stmts) != 1 or stmts[0].type != duckdb.StatementType.SELECT:
        raise ValueError("Only one SELECT query is allowed")
    return con.execute(stmts[0]).fetch_df().head(max_rows)