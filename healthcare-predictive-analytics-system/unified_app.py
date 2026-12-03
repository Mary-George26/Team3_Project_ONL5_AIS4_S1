from fastapi.middleware.wsgi import WSGIMiddleware
from dash import dcc, html
import uvicorn

import Healthcare_api as api_mod
import dashboard as dash_mod

frontend_tab_content = html.Div(
    [
        html.Iframe(
            src="/app",
            style={
                "width": "100%",
                "height": "780px",
                "border": "none",
                "borderRadius": "16px",
                "backgroundColor": "transparent",
                "display": "block",
            },
        ),
    ]
)

main_tabs = dash_mod.app.layout.children[0].children[1]
main_tabs.children.append(
    dcc.Tab(
        label="Patient Prediction",
        value="tab-prediction",
        children=frontend_tab_content,
        className="dashboard-tab",
        selected_className="dashboard-tab--selected",
    )
)

app = api_mod.app
app.mount("/dashboard", WSGIMiddleware(dash_mod.app.server))

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)