from django.contrib import admin
from django.urls import path

from urban_dashboard_app.views import (
    api_dataset,
    api_project_status,
    api_summary,
    api_lulc_map,
    api_lst_map,
    dashboard_home,
    air_quality_api,
    aq_available_api,
    aq_map_api,
    aq_statistics_api,
    aq_trend_api,
    aq_seasonal_api,
    aq_hotspot_api,
    aq_hotspot_raster_png,
    aq_anomaly_api,
    aq_correlation_api,
    aq_all_season_api,
    aq_metadata_api,
    aq_list_api,
)

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", dashboard_home, name="home"),
    path("api/status/", api_project_status, name="api_project_status"),
    path("api/summary/", api_summary, name="api_summary"),
    path("api/dataset/<str:dataset_name>/", api_dataset, name="api_dataset"),
    path("api/lulc/map/", api_lulc_map, name="api_lulc_map"),
    path("api/lst/map/", api_lst_map, name="api_lst_map"),
    path("api/air-quality/", air_quality_api, name="air_quality_api"),
    
    # Express-compatible Air Quality router endpoints
    path("api/air-quality/available", aq_available_api, name="aq_available_api"),
    path("api/air-quality/map", aq_map_api, name="aq_map_api"),
    path("api/air-quality/statistics", aq_statistics_api, name="aq_statistics_api"),
    path("api/air-quality/trend", aq_trend_api, name="aq_trend_api"),
    path("api/air-quality/seasonal", aq_seasonal_api, name="aq_seasonal_api"),
    path("api/air-quality/hotspot", aq_hotspot_api, name="aq_hotspot_api"),
    path("api/air-quality/hotspot-raster-png", aq_hotspot_raster_png, name="aq_hotspot_raster_png"),
    path("api/air-quality/anomaly", aq_anomaly_api, name="aq_anomaly_api"),
    path("api/air-quality/correlation", aq_correlation_api, name="aq_correlation_api"),
    path("api/air-quality/all-season", aq_all_season_api, name="aq_all_season_api"),
    path("api/air-quality/metadata", aq_metadata_api, name="aq_metadata_api"),
    path("api/air-quality/list", aq_list_api, name="aq_list_api"),
    

    # path("api/air-quality/temperature", aq_temperature_api, name="aq_temperature_api"),
    # path("api/air-quality/rainfall", aq_rainfall_api, name="aq_rainfall_api"),
    # path("api/air-quality/relative-humidity", aq_relative_humidity_api, name="aq_relative_humidity_api"),
    # path("api/air-quality/ndvi", aq_ndvi_api, name="aq_ndvi_api"),
    # path("api/air-quality/ndbi", aq_ndbi_api, name="aq_ndbi_api"),
    # path("api/air-quality/so2", aq_so2_api, name="aq_so2_api"),
    # path("api/air-quality/no2", aq_no2_api, name="aq_no2_api"),
    # path("api/air-quality/co", aq_co_api, name="aq_co_api"),
    # path("api/air-quality/o3", aq_o3_api, name="aq_o3_api"),
    # path("api/air-quality/pm2.5", aq_pm25_api, name="aq_pm25_api"),
    # path("api/air-quality/pm10", aq_pm10_api, name="aq_pm10_api"),

]