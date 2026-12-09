"""Chart builders that are reused by more than one section (currently: the heat map)."""
import plotly.express as px
import plotly.graph_objects as go

import config


def heat_map(points, weight_col, weight_label, radius=40):
    """Heat map of NGP parcels. DARKER color = HIGHER value of `weight_col`.

    `points` needs columns: lat, lon, MUNI_CITY, BARANGAY, Records, Area_HA, Species_Count.
    Small dots mark each barangay so it can be hovered; the colored glow is the heat.
    """
    new_api = hasattr(px, "density_map")          # plotly >= 5.24 (MapLibre); older = Mapbox
    center = dict(lat=float(points["lat"].mean()), lon=float(points["lon"].mean()))
    common = dict(lat="lat", lon="lon", z=weight_col, radius=radius, center=center,
                  zoom=config.MAP_ZOOM, color_continuous_scale=config.HEAT_SCALE,
                  labels={weight_col: weight_label})
    if new_api:
        fig = px.density_map(points, map_style="carto-positron", **common)
        marker_cls = go.Scattermap
    else:
        fig = px.density_mapbox(points, mapbox_style="carto-positron", **common)
        marker_cls = go.Scattermapbox

    hover = [f"<b>{r.BARANGAY}</b>, {r.MUNI_CITY}<br>Parcels: {int(r.Records)}"
             f"<br>Area: {r.Area_HA:.1f} ha<br>Different trees: {int(r.Species_Count)}"
             for r in points.itertuples()]
    fig.add_trace(marker_cls(lat=points["lat"], lon=points["lon"], mode="markers",
                             marker=dict(size=6, color="#0f3d3d"), text=hover,
                             hoverinfo="text", name="Barangay", showlegend=False))
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=40, b=10),
                      title=f"NGP Heat Map — {weight_label} (darker = higher)",
                      coloraxis_colorbar=dict(title=weight_label))
    return fig
