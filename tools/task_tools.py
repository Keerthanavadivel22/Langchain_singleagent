from tools.sql_tools import (
    inspect_database,
    execute_sql
)

from tools.analysis_tools import (
    analyze_sql_result
)

from tools.visualization_tools import (
    create_chart
)


task_tools = [
    inspect_database,
    execute_sql,
    analyze_sql_result,
    create_chart
]