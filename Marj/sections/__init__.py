"""One module per dashboard page. Each exposes render(ctx). To add a page, create a module and list it here."""
from sections import model_construction, performance, preprocessing, recommendations, site_factors

SECTIONS = {
    "Data Preprocessing & Cleaning": preprocessing.render,
    "Site Factors of Commodity Suitability": site_factors.render,
    "Predictive Model Construction": model_construction.render,
    "Model Performance & Feature Importance": performance.render,
    "Commodity Selection Recommendations": recommendations.render,
}
