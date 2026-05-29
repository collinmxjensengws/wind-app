import React, { useRef, useEffect, useState } from 'react';
import mapboxgl from 'mapbox-gl';
import axios from 'axios';
import { stations } from './stations';

mapboxgl.accessToken = import.meta.env.VITE_MAPBOX_TOKEN || '';

function WindArrow({ direction }) {
  return (
    <svg
      width="20"
      height="20"
      viewBox="0 0 24 24"
      style={{ transform: `rotate(${direction}deg)` }}
      className="inline-block"
    >
      <path
        d="M12 2l-7 7h4v10h6V9h4z"
        fill="currentColor"
      />
    </svg>
  );
}

function MiniBarChart({ forecast, width = 180, height = 40 }) {
  if (!forecast || forecast.length === 0) return null;

  const maxSpeed = Math.max(...forecast.map(f => f.wind_speed));
  const barWidth = width / forecast.length - 2;

  return (
    <svg width={width} height={height} className="mt-1">
      {forecast.map((hour, idx) => {
        const barHeight = (hour.wind_speed / maxSpeed) * (height - 5);
        const x = idx * (barWidth + 2);
        const y = height - barHeight;

        return (
          <g key={idx}>
            <rect
              x={x}
              y={y}
              width={barWidth}
              height={barHeight}
              fill="rgba(59, 130, 246, 0.8)"
              className="hover:fill-blue-400 transition-colors"
            />
            <text
              x={x + barWidth / 2}
              y={height - 2}
              textAnchor="middle"
              fill="white"
              fontSize="8"
            >
              {hour.hour}h
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function LineChart({ data, width = 800, height = 200 }) {
  if (!data || data.length === 0) return null;

  const padding = { top: 20, right: 40, bottom: 40, left: 50 };
  const chartWidth = width - padding.left - padding.right;
  const chartHeight = height - padding.top - padding.bottom;

  // Find min and max values
  const speeds = data.map(d => d.wind_speed);
  const minSpeed = Math.min(...speeds) - 2;
  const maxSpeed = Math.max(...speeds) + 2;

  // Create points for the line
  const points = data.map((d, i) => {
    const x = (i / (data.length - 1)) * chartWidth + padding.left;
    const y = padding.top + chartHeight - ((d.wind_speed - minSpeed) / (maxSpeed - minSpeed)) * chartHeight;
    return { x, y, ...d };
  });

  // Create path string
  const pathString = points.map((p, i) =>
    `${i === 0 ? 'M' : 'L'} ${p.x} ${p.y}`
  ).join(' ');

  // Y-axis labels
  const yLabels = [];
  for (let i = 0; i <= 5; i++) {
    const value = minSpeed + (maxSpeed - minSpeed) * (i / 5);
    const y = padding.top + chartHeight - (i / 5) * chartHeight;
    yLabels.push({ y, value: value.toFixed(1) });
  }

  return (
    <svg width={width} height={height} className="w-full">
      {/* Grid lines */}
      {yLabels.map((label, i) => (
        <line
          key={i}
          x1={padding.left}
          y1={label.y}
          x2={width - padding.right}
          y2={label.y}
          stroke="rgba(255, 255, 255, 0.1)"
          strokeDasharray="2,2"
        />
      ))}

      {/* X-axis */}
      <line
        x1={padding.left}
        y1={height - padding.bottom}
        x2={width - padding.right}
        y2={height - padding.bottom}
        stroke="rgba(255, 255, 255, 0.3)"
      />

      {/* Y-axis */}
      <line
        x1={padding.left}
        y1={padding.top}
        x2={padding.left}
        y2={height - padding.bottom}
        stroke="rgba(255, 255, 255, 0.3)"
      />

      {/* Line path */}
      <path
        d={pathString}
        fill="none"
        stroke="rgba(59, 130, 246, 1)"
        strokeWidth="3"
      />

      {/* Area under line */}
      <path
        d={`${pathString} L ${points[points.length - 1].x} ${height - padding.bottom} L ${padding.left} ${height - padding.bottom} Z`}
        fill="url(#gradient)"
        opacity="0.3"
      />

      {/* Gradient definition */}
      <defs>
        <linearGradient id="gradient" x1="0%" y1="0%" x2="0%" y2="100%">
          <stop offset="0%" stopColor="rgba(59, 130, 246, 0.8)" />
          <stop offset="100%" stopColor="rgba(59, 130, 246, 0.1)" />
        </linearGradient>
      </defs>

      {/* Data points */}
      {points.map((point, i) => (
        <g key={i}>
          <circle
            cx={point.x}
            cy={point.y}
            r="4"
            fill="white"
            stroke="rgba(59, 130, 246, 1)"
            strokeWidth="2"
          />
          <text
            x={point.x}
            y={point.y - 10}
            textAnchor="middle"
            fill="white"
            fontSize="11"
            fontWeight="bold"
          >
            {point.wind_speed}
          </text>
        </g>
      ))}

      {/* X-axis labels */}
      {points.map((point, i) => (
        i % 2 === 0 && (
          <text
            key={`x-${i}`}
            x={point.x}
            y={height - padding.bottom + 20}
            textAnchor="middle"
            fill="rgba(255, 255, 255, 0.6)"
            fontSize="10"
          >
            {i}h
          </text>
        )
      ))}

      {/* Y-axis labels */}
      {yLabels.map((label, i) => (
        <text
          key={`y-${i}`}
          x={padding.left - 10}
          y={label.y + 5}
          textAnchor="end"
          fill="rgba(255, 255, 255, 0.6)"
          fontSize="10"
        >
          {label.value}
        </text>
      ))}

      {/* Y-axis title */}
      <text
        x={15}
        y={height / 2}
        textAnchor="middle"
        fill="rgba(255, 255, 255, 0.8)"
        fontSize="12"
        transform={`rotate(-90 15 ${height / 2})`}
      >
        Wind Speed (mph)
      </text>
    </svg>
  );
}

function ForecastModal({ data, onClose }) {
  if (!data) return null;

  return (
    <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-20 p-4">
      <div className="bg-gray-900 text-white rounded-lg max-w-4xl w-full max-h-[90vh] overflow-auto">
        <div className="sticky top-0 bg-gray-900 p-6 border-b border-gray-700">
          <div className="flex justify-between items-start">
            <div>
              <h2 className="text-2xl font-bold mb-2">Wind Forecast</h2>
              <p className="text-gray-400">
                Location: {data.lat.toFixed(4)}, {data.lon.toFixed(4)} • Region: {data.region} • Elevation: {data.elevation} ft
              </p>
            </div>
            <button
              onClick={onClose}
              className="text-gray-400 hover:text-white text-2xl"
            >
              ×
            </button>
          </div>
        </div>

        <div className="p-6">
          {/* Current Conditions */}
          <div className="mb-8 p-4 bg-gray-800 rounded-lg">
            <div className="flex justify-between items-start mb-4">
              <h3 className="text-lg font-bold text-blue-400">Current Conditions</h3>
              <div className="flex gap-4">
                <div className="text-center">
                  <div className="text-xs text-gray-400">Wind Surf</div>
                  <div className={`text-2xl font-bold ${calculateWindSurfRating(data.forecast_12hr).color}`}>
                    {calculateWindSurfRating(data.forecast_12hr).rating}
                  </div>
                  <div className="text-xs text-gray-500">
                    {calculateWindSurfRating(data.forecast_12hr).description}
                  </div>
                </div>
                <div className="text-center">
                  <div className="text-xs text-gray-400">Wake Surf</div>
                  <div className={`text-2xl font-bold ${data.enhanced_wake_surf_rating ? data.enhanced_wake_surf_rating.color : calculateWakeSurfRating(data.forecast_12hr).color}`}>
                    {data.enhanced_wake_surf_rating ? data.enhanced_wake_surf_rating.rating : calculateWakeSurfRating(data.forecast_12hr).rating}
                  </div>
                  <div className="text-xs text-gray-500">
                    {data.enhanced_wake_surf_rating ? data.enhanced_wake_surf_rating.description : calculateWakeSurfRating(data.forecast_12hr).description}
                  </div>
                  {data.enhanced_wake_surf_rating && (
                    <div className="text-xs text-green-400 mt-1">
                      ⚡ ML Enhanced
                    </div>
                  )}
                </div>
              </div>
            </div>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
              <div>
                <p className="text-gray-400 text-sm">Wind Speed</p>
                <p className="text-2xl font-bold">{data.wind_speed} mph</p>
              </div>
              <div>
                <p className="text-gray-400 text-sm">Direction</p>
                <p className="text-2xl font-bold flex items-center">
                  {data.wind_direction_cardinal}
                  <WindArrow direction={data.wind_direction} />
                </p>
              </div>
              <div>
                <p className="text-gray-400 text-sm">Temperature</p>
                <p className="text-2xl font-bold">{data.temperature || data.current_conditions?.temperature}°F</p>
              </div>
              <div>
                <p className="text-gray-400 text-sm">Elevation</p>
                <p className="text-2xl font-bold">{data.elevation} ft</p>
              </div>
            </div>
            <div className="grid grid-cols-3 gap-4 mt-4">
              <div>
                <p className="text-gray-400 text-sm">Humidity</p>
                <p className="text-lg">{data.humidity || data.current_conditions?.humidity || 'N/A'}%</p>
              </div>
              <div>
                <p className="text-gray-400 text-sm">Pressure</p>
                <p className="text-lg">{data.pressure || data.current_conditions?.pressure || 'N/A'} mb</p>
              </div>
              <div>
                <p className="text-gray-400 text-sm">Visibility</p>
                <p className="text-lg">{data.visibility || data.current_conditions?.visibility || 'N/A'} mi</p>
              </div>
            </div>
          </div>

          {/* 12-Hour Forecast Graph */}
          <div>
            <h3 className="text-lg font-bold mb-4 text-blue-400">12-Hour Wind Speed Forecast</h3>
            <div className="bg-gray-800 rounded-lg p-4">
              <LineChart data={data.forecast_12hr} width={800} height={250} />
            </div>

            {/* Wind Direction Timeline */}
            <div className="mt-4">
              <h4 className="text-sm font-semibold mb-2 text-gray-400">Wind Direction</h4>
              <div className="flex gap-1 overflow-x-auto">
                {data.forecast_12hr.map((hour, idx) => (
                  <div key={idx} className="flex flex-col items-center min-w-[50px]">
                    <WindArrow direction={hour.wind_direction} />
                    <span className="text-xs text-gray-500 mt-1">{hour.wind_direction_cardinal || degreesToCardinal(hour.wind_direction)}</span>
                    <span className="text-xs text-gray-600">{idx}h</span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Extended ML Forecasts */}
          {data.extended_forecast && (
            <div className="mt-8">
              <h3 className="text-lg font-bold mb-4 text-green-400">⚡ Extended ML Forecasts</h3>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                {/* 24-Hour Forecast */}
                <div className="bg-gray-800 rounded-lg p-4">
                  <h4 className="text-sm font-semibold mb-2 text-blue-300">24-Hour Forecast</h4>
                  <div className="space-y-2">
                    {data.extended_forecast.forecast_24hr && data.extended_forecast.forecast_24hr.slice(0, 6).map((speed, idx) => (
                      <div key={idx} className="flex justify-between text-xs">
                        <span className="text-gray-400">{idx * 4}h:</span>
                        <span className="text-white">{speed.toFixed(1)} mph</span>
                      </div>
                    ))}
                    <div className="text-xs text-gray-500 mt-2">
                      Quality: {data.extended_forecast.forecast_quality || 'ml_enhanced'}
                    </div>
                  </div>
                </div>

                {/* 48-Hour Forecast */}
                <div className="bg-gray-800 rounded-lg p-4">
                  <h4 className="text-sm font-semibold mb-2 text-blue-300">48-Hour Forecast</h4>
                  <div className="space-y-2">
                    {data.extended_forecast.forecast_48hr && data.extended_forecast.forecast_48hr.filter((_, idx) => idx % 8 === 0).slice(0, 6).map((speed, idx) => (
                      <div key={idx} className="flex justify-between text-xs">
                        <span className="text-gray-400">{idx * 8}h:</span>
                        <span className="text-white">{speed.toFixed(1)} mph</span>
                      </div>
                    ))}
                  </div>
                </div>

                {/* 72-Hour Forecast */}
                <div className="bg-gray-800 rounded-lg p-4">
                  <h4 className="text-sm font-semibold mb-2 text-blue-300">72-Hour Forecast</h4>
                  <div className="space-y-2">
                    {data.extended_forecast.forecast_72hr && data.extended_forecast.forecast_72hr.filter((_, idx) => idx % 12 === 0).slice(0, 6).map((speed, idx) => (
                      <div key={idx} className="flex justify-between text-xs">
                        <span className="text-gray-400">{idx * 12}h:</span>
                        <span className="text-white">{speed.toFixed(1)} mph</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Microclimate Insights */}
          {data.microclimate && (
            <div className="mt-8">
              <h3 className="text-lg font-bold mb-4 text-green-400">🏔️ Microclimate Analysis</h3>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="bg-gray-800 rounded-lg p-4">
                  <h4 className="text-sm font-semibold mb-3 text-blue-300">Terrain Effects</h4>
                  <div className="space-y-2">
                    <div className="flex justify-between">
                      <span className="text-gray-400 text-xs">Corrected Wind:</span>
                      <span className="text-white text-sm font-semibold">
                        {data.microclimate.corrected_wind_speed?.toFixed(1) || data.wind_speed} mph
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-gray-400 text-xs">Terrain Effect:</span>
                      <span className="text-white text-xs">
                        {data.microclimate.terrain_effect || 'unknown'}
                      </span>
                    </div>
                    {data.microclimate.thermal_influence !== undefined && (
                      <div className="flex justify-between">
                        <span className="text-gray-400 text-xs">Thermal Influence:</span>
                        <span className="text-white text-xs">
                          {(data.microclimate.thermal_influence * 100).toFixed(0)}%
                        </span>
                      </div>
                    )}
                    {data.microclimate.shelter_factor !== undefined && (
                      <div className="flex justify-between">
                        <span className="text-gray-400 text-xs">Shelter Factor:</span>
                        <span className="text-white text-xs">
                          {(data.microclimate.shelter_factor * 100).toFixed(0)}%
                        </span>
                      </div>
                    )}
                    {data.microclimate.lake_effect !== undefined && (
                      <div className="flex justify-between">
                        <span className="text-gray-400 text-xs">Lake Effect:</span>
                        <span className="text-white text-xs">
                          {(data.microclimate.lake_effect * 100).toFixed(0)}%
                        </span>
                      </div>
                    )}
                  </div>
                </div>

                <div className="bg-gray-800 rounded-lg p-4">
                  <h4 className="text-sm font-semibold mb-3 text-blue-300">Model Confidence</h4>
                  <div className="space-y-2">
                    <div className="flex justify-between">
                      <span className="text-gray-400 text-xs">Correction Confidence:</span>
                      <span className="text-white text-sm">
                        {((data.microclimate.correction_confidence || 0.5) * 100).toFixed(0)}%
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-gray-400 text-xs">Model Version:</span>
                      <span className="text-white text-xs">
                        {data.microclimate.model_version || 'v1.0'}
                      </span>
                    </div>
                    {data.microclimate.insights && (
                      <div className="mt-3 pt-2 border-t border-gray-700">
                        <p className="text-xs text-gray-400 mb-1">Insights:</p>
                        {Object.entries(data.microclimate.insights).map(([key, value]) => (
                          <div key={key} className="flex justify-between">
                            <span className="text-gray-500 text-xs capitalize">{key.replace('_', ' ')}:</span>
                            <span className="text-gray-300 text-xs">{value}</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Pattern Analysis */}
          {data.pattern_analysis && (
            <div className="mt-8">
              <h3 className="text-lg font-bold mb-4 text-green-400">🔗 Wind Pattern Analysis</h3>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="bg-gray-800 rounded-lg p-4">
                  <h4 className="text-sm font-semibold mb-3 text-blue-300">Regional Patterns</h4>
                  <div className="space-y-2">
                    <div className="flex justify-between">
                      <span className="text-gray-400 text-xs">Station Cluster:</span>
                      <span className="text-white text-xs">
                        {data.pattern_analysis.station_cluster || 'unknown'}
                      </span>
                    </div>
                    {data.pattern_analysis.similarity_score !== undefined && (
                      <div className="flex justify-between">
                        <span className="text-gray-400 text-xs">Similarity Score:</span>
                        <span className="text-white text-xs">
                          {(data.pattern_analysis.similarity_score * 100).toFixed(0)}%
                        </span>
                      </div>
                    )}
                    {data.pattern_analysis.anomaly_score !== undefined && (
                      <div className="flex justify-between">
                        <span className="text-gray-400 text-xs">Anomaly Score:</span>
                        <span className="text-white text-xs">
                          {(data.pattern_analysis.anomaly_score * 100).toFixed(0)}%
                        </span>
                      </div>
                    )}
                    {data.pattern_analysis.regional_correlation !== undefined && (
                      <div className="flex justify-between">
                        <span className="text-gray-400 text-xs">Regional Correlation:</span>
                        <span className="text-white text-xs">
                          {(data.pattern_analysis.regional_correlation * 100).toFixed(0)}%
                        </span>
                      </div>
                    )}
                  </div>
                </div>

                <div className="bg-gray-800 rounded-lg p-4">
                  <h4 className="text-sm font-semibold mb-3 text-blue-300">Pattern Insights</h4>
                  <div className="space-y-2">
                    <div className="flex justify-between">
                      <span className="text-gray-400 text-xs">Pattern Confidence:</span>
                      <span className="text-white text-sm">
                        {((data.pattern_analysis.pattern_confidence || 0.5) * 100).toFixed(0)}%
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-gray-400 text-xs">Dominant Pattern:</span>
                      <span className="text-white text-xs">
                        {data.pattern_analysis.dominant_pattern || 'typical'}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-gray-400 text-xs">Model Version:</span>
                      <span className="text-white text-xs">
                        {data.pattern_analysis.model_version || 'v1.0'}
                      </span>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Closest Stations Info */}
          {data.closest_stations && data.closest_stations.length > 0 && (
            <div className="mt-6">
              <h3 className="text-lg font-bold mb-4 text-blue-400">Station Data</h3>
              <div className="space-y-3">
                {data.closest_stations.map((station, idx) => (
                  <div key={idx} className="bg-gray-800 rounded-lg p-3">
                    <div className="flex justify-between items-start mb-2">
                      <div>
                        <p className="font-semibold text-white">{station.name}</p>
                        <p className="text-xs text-gray-400">{station.distance_miles} miles away</p>
                      </div>
                      <div className="text-right">
                        <p className="text-sm font-bold">{station.wind_speed} mph</p>
                        {station.wind_direction !== undefined && (
                          <p className="text-xs text-gray-400">
                            {station.wind_direction_cardinal || degreesToCardinal(station.wind_direction)} ({station.wind_direction}°)
                          </p>
                        )}
                      </div>
                    </div>
                    <div className="flex justify-between items-center">
                      {station.elevation && (
                        <p className="text-xs text-gray-500">Elevation: {station.elevation} ft</p>
                      )}
                      {station.updated && (
                        <p className="text-xs text-gray-500">
                          Updated: {new Date(station.updated).toLocaleTimeString('en-US', {
                            hour: 'numeric',
                            minute: '2-digit',
                            hour12: true
                          })}
                        </p>
                      )}
                    </div>
                  </div>
                ))}
              </div>
              <p className="text-xs text-gray-500 mt-3">
                Using {data.stations_used} stations within 20 miles for interpolation
              </p>
            </div>
          )}

          {/* Data Quality Info */}
          <div className="mt-6 p-3 bg-gray-800 rounded text-sm text-gray-400">
            <div className="flex justify-between items-center mb-2">
              <span>Data Source: {data.data_source} • Model: {data.model} • Confidence: {(data.confidence * 100).toFixed(0)}%</span>
              {(data.extended_forecast || data.microclimate || data.pattern_analysis) && (
                <span className="text-green-400 text-xs font-semibold">⚡ ML ENHANCED</span>
              )}
            </div>
            {data.enhanced_wake_surf_rating && data.enhanced_wake_surf_rating.enhancement_source && (
              <div className="text-xs text-green-300">
                Enhanced surf rating powered by {data.enhanced_wake_surf_rating.enhancement_source}
                {data.enhanced_wake_surf_rating.confidence_score &&
                  ` • Confidence: ${(data.enhanced_wake_surf_rating.confidence_score * 100).toFixed(0)}%`
                }
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

function calculateWindSurfRating(forecastData) {
  if (!forecastData || forecastData.length === 0) return { rating: 'No', color: 'text-red-400' };

  // Get next 6 hours of forecast
  const next6Hours = forecastData.slice(0, 6);
  const windSpeeds = next6Hours.map(h => h.wind_speed);

  // Calculate conditions
  const allBelow10 = windSpeeds.every(speed => speed < 10);
  const someBelow10 = windSpeeds.some(speed => speed < 10);
  const avgWind = windSpeeds.reduce((a, b) => a + b, 0) / windSpeeds.length;

  // Wind Surf Rating: Higher wind = GO, Lower wind = No
  if (allBelow10) {
    return { rating: 'No', color: 'text-red-400', description: 'Too calm' };
  } else if (someBelow10 || avgWind < 12) {
    return { rating: 'Maybe', color: 'text-yellow-400', description: 'Check conditions' };
  } else {
    return { rating: 'GO!', color: 'text-green-400', description: 'Perfect conditions!' };
  }
}

function calculateWakeSurfRating(forecastData) {
  if (!forecastData || forecastData.length === 0) return { rating: 'No', color: 'text-red-400' };

  // Get next 6 hours of forecast
  const next6Hours = forecastData.slice(0, 6);
  const windSpeeds = next6Hours.map(h => h.wind_speed);

  // Calculate average wind speed
  const avgWind = windSpeeds.reduce((a, b) => a + b, 0) / windSpeeds.length;

  // Wake Surf Rating based on average wind speed
  if (avgWind < 8) {
    return { rating: 'GO!', color: 'text-green-400', description: 'Perfect glass!' };
  } else if (avgWind >= 8 && avgWind <= 12) {
    return { rating: 'Maybe', color: 'text-yellow-400', description: 'Manageable wind' };
  } else {
    return { rating: 'No', color: 'text-red-400', description: 'Too choppy' };
  }
}

function App() {
  const mapContainer = useRef(null);
  const map = useRef(null);
  const [lng, setLng] = useState(-110.5);
  const [lat, setLat] = useState(39.5);
  const [zoom, setZoom] = useState(5);
  const [windData, setWindData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [markers, setMarkers] = useState([]);
  const [showForecast, setShowForecast] = useState(false);
  const [forecastData, setForecastData] = useState(null);
  const [stationMarkers, setStationMarkers] = useState([]);
  const [selectedRegion, setSelectedRegion] = useState('utah');
  const [customSpots, setCustomSpots] = useState([]);
  const [expandedSpot, setExpandedSpot] = useState(null);
  const [lastCustomSpotUpdate, setLastCustomSpotUpdate] = useState(null);

  // Predefined regions and custom spots
  const regions = {
    utah: {
      name: 'Utah',
      center: [-111.8, 40.2],
      zoom: 8,
      customSpots: [
        {
          id: 'deer-creek',
          name: 'Deer Creek Reservoir',
          points: [
            { lat: 40.4109, lon: -111.5214, label: 'Deer Creek - Spot 1' },
            { lat: 40.4377, lon: -111.5001, label: 'Deer Creek - Spot 2' },
            { lat: 40.4681, lon: -111.4814, label: 'Deer Creek - Spot 3' }
          ]
        },
        {
          id: 'utah-lake',
          name: 'Utah Lake',
          points: [
            { lat: 40.1189, lon: -111.8854, label: 'Utah Lake - Spot 1' },
            { lat: 40.2133, lon: -111.8237, label: 'Utah Lake - Spot 2' },
            { lat: 40.3006, lon: -111.8237, label: 'Utah Lake - Spot 3' }
          ]
        }
      ]
    },
    texas: {
      name: 'Texas',
      center: [-97.5, 31.0],
      zoom: 6,
      customSpots: [
        {
          id: 'lake-travis',
          name: 'Lake Travis',
          points: [
            { lat: 30.3900, lon: -97.9200, label: 'Lake Travis - Main' },
            { lat: 30.4100, lon: -97.9000, label: 'Lake Travis - North' }
          ]
        },
        {
          id: 'lake-austin',
          name: 'Lake Austin',
          points: [
            { lat: 30.3200, lon: -97.8100, label: 'Lake Austin - Center' }
          ]
        }
      ]
    }
  };

  useEffect(() => {
    if (map.current) return;

    const initialRegion = regions[selectedRegion];
    map.current = new mapboxgl.Map({
      container: mapContainer.current,
      style: 'mapbox://styles/mapbox/outdoors-v12',
      center: initialRegion.center,
      zoom: initialRegion.zoom,
      terrain: { 'source': 'mapbox-dem', 'exaggeration': 1.5 }
    });

    // Add terrain source
    map.current.on('load', () => {
      map.current.addSource('mapbox-dem', {
        'type': 'raster-dem',
        'url': 'mapbox://mapbox.mapbox-terrain-dem-v1',
        'tileSize': 512,
        'maxzoom': 14
      });

      // Add sky layer for 3D effect
      map.current.addLayer({
        'id': 'sky',
        'type': 'sky',
        'paint': {
          'sky-type': 'atmosphere',
          'sky-atmosphere-sun': [0.0, 90.0],
          'sky-atmosphere-sun-intensity': 15
        }
      });
    });

    map.current.on('move', () => {
      setLng(map.current.getCenter().lng.toFixed(4));
      setLat(map.current.getCenter().lat.toFixed(4));
      setZoom(map.current.getZoom().toFixed(2));
    });

    map.current.on('click', (e) => {
      const clickedLat = e.lngLat.lat;
      const clickedLng = e.lngLat.lng;
      fetchWindData(clickedLat, clickedLng);
    });

    // Use imported stations array - 165 total stations
    const stationsToUse = stations; /* [
      // TEXAS STATIONS (50 total)
      {lat: 32.7767, lon: -96.7970, name: "Dallas Love Field"},
      {lat: 32.8968, lon: -97.0380, name: "DFW International"},
      {lat: 32.7357, lon: -97.1081, name: "Fort Worth Meacham"},
      {lat: 33.0198, lon: -96.7195, name: "Plano"},
      {lat: 32.7555, lon: -96.5809, name: "Mesquite"},
      {lat: 32.9137, lon: -96.6386, name: "Garland"},
      {lat: 33.2148, lon: -97.1331, name: "Denton"},
      {lat: 29.7604, lon: -95.3698, name: "Houston Intercontinental"},
      {lat: 29.6454, lon: -95.2789, name: "Houston Hobby"},
      {lat: 29.7030, lon: -95.4012, name: "Houston Downtown"},
      {lat: 29.6224, lon: -95.6560, name: "Sugar Land"},
      {lat: 29.5585, lon: -95.0895, name: "Pasadena"},
      {lat: 29.9902, lon: -95.3368, name: "Spring"},
      {lat: 29.3013, lon: -94.7977, name: "Galveston"},
      {lat: 30.2672, lon: -97.7431, name: "Austin-Bergstrom"},
      {lat: 30.3894, lon: -97.7686, name: "Austin North"},
      {lat: 29.4241, lon: -98.4936, name: "San Antonio Intl"},
      {lat: 29.5339, lon: -98.4683, name: "San Antonio Stinson"},
      {lat: 29.9583, lon: -97.9414, name: "San Marcos"},
      {lat: 30.5082, lon: -97.6789, name: "Round Rock"},
      {lat: 30.6280, lon: -97.6801, name: "Georgetown"},
      {lat: 31.7619, lon: -106.4850, name: "El Paso Intl"},
      {lat: 31.8672, lon: -106.2631, name: "El Paso East"},
      {lat: 31.8111, lon: -106.3777, name: "Fort Bliss"},
      {lat: 31.9423, lon: -102.2019, name: "Odessa"},
      {lat: 32.2876, lon: -102.0779, name: "Midland"},
      {lat: 33.5779, lon: -101.8552, name: "Lubbock Preston Smith"},
      {lat: 33.6618, lon: -101.8227, name: "Lubbock Reese"},
      {lat: 35.2072, lon: -101.7837, name: "Amarillo"},
      {lat: 35.1658, lon: -101.7128, name: "Amarillo Tradewind"},
      {lat: 36.0942, lon: -101.7709, name: "Dumas"},
      {lat: 34.0684, lon: -101.0468, name: "Plainview"},
      {lat: 32.3513, lon: -95.4103, name: "Tyler Pounds"},
      {lat: 32.2401, lon: -95.3264, name: "Tyler South"},
      {lat: 32.5232, lon: -94.3077, name: "Marshall"},
      {lat: 31.6107, lon: -94.6528, name: "Nacogdoches"},
      {lat: 32.5110, lon: -93.7450, name: "Shreveport Regional"},
      {lat: 31.4638, lon: -100.4370, name: "San Angelo Regional"},
      {lat: 31.3672, lon: -100.4963, name: "San Angelo Mathis"},
      {lat: 31.0605, lon: -97.8278, name: "Killeen-Fort Hood"},
      {lat: 30.8996, lon: -97.7897, name: "Killeen Skylark"},
      {lat: 31.1426, lon: -97.4075, name: "Temple"},
      {lat: 31.5360, lon: -97.1883, name: "Waco Regional"},
      {lat: 30.5885, lon: -96.3639, name: "College Station"},
      {lat: 27.5006, lon: -97.8561, name: "Corpus Christi Intl"},
      {lat: 27.7703, lon: -97.5011, name: "Corpus Christi NAS"},
      {lat: 26.2034, lon: -98.2300, name: "McAllen Miller"},
      {lat: 26.1759, lon: -97.6542, name: "Harlingen"},
      {lat: 25.9061, lon: -97.4258, name: "Brownsville"},
      {lat: 27.7736, lon: -98.0697, name: "Alice"},
      {lat: 28.4527, lon: -98.5195, name: "Cotulla"},
      {lat: 28.0275, lon: -97.0452, name: "Victoria Regional"},
      // UTAH STATIONS (48 total)
      {lat: 40.7608, lon: -111.8910, name: "Salt Lake City Intl"},
      {lat: 40.6989, lon: -111.9577, name: "Salt Lake City West"},
      {lat: 40.7002, lon: -111.8385, name: "Salt Lake City East"},
      {lat: 40.6694, lon: -111.9380, name: "West Valley City"},
      {lat: 40.5233, lon: -111.8878, name: "Sandy"},
      {lat: 40.5711, lon: -111.9710, name: "West Jordan"},
      {lat: 40.4768, lon: -111.9188, name: "Draper"},
      {lat: 40.6077, lon: -111.9399, name: "Taylorsville"},
      {lat: 41.2230, lon: -111.9738, name: "Ogden-Hinckley"},
      {lat: 41.1483, lon: -112.0621, name: "Ogden Hill AFB"},
      {lat: 41.0607, lon: -111.9711, name: "Layton"},
      {lat: 40.9969, lon: -111.9044, name: "Kaysville"},
      {lat: 40.8893, lon: -111.8807, name: "Bountiful"},
      {lat: 40.2338, lon: -111.6585, name: "Provo Municipal"},
      {lat: 40.3769, lon: -111.7952, name: "Lehi"},
      {lat: 40.3328, lon: -111.7335, name: "American Fork"},
      {lat: 40.2969, lon: -111.6947, name: "Orem"},
      {lat: 40.1135, lon: -111.6585, name: "Springville"},
      {lat: 40.0005, lon: -111.5010, name: "Spanish Fork"},
      {lat: 41.7369, lon: -111.8338, name: "Logan-Cache"},
      {lat: 41.9208, lon: -111.8135, name: "Richmond"},
      {lat: 41.6104, lon: -111.9024, name: "Hyrum"},
      {lat: 41.8859, lon: -111.5799, name: "Garden City"},
      {lat: 37.0965, lon: -113.5684, name: "St. George Regional"},
      {lat: 37.2289, lon: -113.5208, name: "Washington"},
      {lat: 37.0042, lon: -113.5124, name: "Hurricane"},
      {lat: 37.6775, lon: -112.1611, name: "Cedar City Regional"},
      {lat: 37.7005, lon: -112.5811, name: "Parowan"},
      {lat: 37.8372, lon: -112.3916, name: "Brian Head"},
      {lat: 40.4555, lon: -109.5287, name: "Vernal Regional"},
      {lat: 40.0894, lon: -109.6773, name: "Roosevelt"},
      {lat: 39.3210, lon: -111.0937, name: "Price Carbon County"},
      {lat: 39.5986, lon: -110.8107, name: "Helper"},
      {lat: 38.5733, lon: -109.5498, name: "Moab Canyonlands"},
      {lat: 38.7456, lon: -109.5647, name: "Moab North"},
      {lat: 37.8883, lon: -109.3434, name: "Monticello"},
      {lat: 37.6282, lon: -109.4784, name: "Blanding"},
      {lat: 38.9556, lon: -111.8594, name: "Salina-Gunnison"},
      {lat: 39.2686, lon: -112.5564, name: "Delta"},
      {lat: 38.3889, lon: -112.5826, name: "Fillmore"},
      {lat: 38.7661, lon: -112.0849, name: "Richfield"},
      {lat: 40.9147, lon: -111.8801, name: "Park City"},
      {lat: 40.6481, lon: -111.4979, name: "Alta"},
      {lat: 40.5818, lon: -111.6380, name: "Snowbird"},
      {lat: 40.6089, lon: -111.5831, name: "Brighton"},
    ]; */

    const stationMarkerElements = [];
    stationsToUse.forEach(station => {
      // Create a red dot element for each station
      const el = document.createElement('div');
      el.style.cssText = `
        width: 8px;
        height: 8px;
        background-color: rgba(239, 68, 68, 0.8);
        border: 1px solid white;
        border-radius: 50%;
        cursor: pointer;
      `;

      // Create marker
      const marker = new mapboxgl.Marker(el, { anchor: 'center' })
        .setLngLat([station.lon, station.lat])
        .setPopup(new mapboxgl.Popup({ offset: 25 }).setText(station.name))
        .addTo(map.current);

      stationMarkerElements.push(marker);
    });

    setStationMarkers(stationMarkerElements);

    // Load initial custom spots
    loadCustomSpots();
  }, [selectedRegion]);

  // Auto-update custom spots every 30 seconds
  useEffect(() => {
    const interval = setInterval(() => {
      if (customSpots.length > 0) {
        console.log('Auto-refreshing custom spots...');
        loadCustomSpots();
      }
    }, 30000); // 30 seconds

    return () => clearInterval(interval);
  }, [customSpots, selectedRegion]);

  // Function to handle region change
  const handleRegionChange = (newRegion) => {
    setSelectedRegion(newRegion);
    const region = regions[newRegion];

    if (map.current) {
      map.current.flyTo({
        center: region.center,
        zoom: region.zoom,
        duration: 2000
      });
    }

    // Clear existing custom spots and reload new ones
    clearCustomSpots();
    setTimeout(() => loadCustomSpots(), 500);
  };

  // Function to load custom spots for the selected region - grouped by lake
  const loadCustomSpots = async () => {
    const region = regions[selectedRegion];
    const spotGroups = [];

    console.log(`Loading custom spots for ${selectedRegion} region...`);

    for (const spot of region.customSpots) {
      const spotData = {
        id: spot.id,
        name: spot.name,
        points: []
      };

      for (const point of spot.points) {
        try {
          // Get wind data for this point
          const response = await axios.post(
            import.meta.env.VITE_API_URL || 'http://localhost:3000/predict',
            { lat: point.lat, lon: point.lon }
          );

          if (response.data) {
            const wakeSurfRating = calculateWakeSurfRating(response.data.forecast_12hr);

            // Log 6-hour forecast data for debugging
            const next6Hours = response.data.forecast_12hr.slice(0, 6);
            const windSpeeds = next6Hours.map(h => h.wind_speed);
            const avgWind6Hr = windSpeeds.reduce((a, b) => a + b, 0) / windSpeeds.length;

            console.log(`${point.label}: Current: ${response.data.wind_speed} mph, 6hr avg: ${avgWind6Hr.toFixed(1)} mph, Rating: ${wakeSurfRating.rating}`);

            spotData.points.push({
              ...point,
              windData: response.data,
              wakeSurfRating: wakeSurfRating
            });
          }
        } catch (error) {
          console.error(`Failed to load data for ${point.label}:`, error);
        }
      }

      // Calculate lake-level rating based on best individual point rating
      if (spotData.points.length > 0) {
        const avgWindSpeed = spotData.points.reduce((sum, p) => sum + p.windData.wind_speed, 0) / spotData.points.length;

        // Find the best (most favorable) wake surf rating among all points
        // Priority: GO! > Maybe > No
        let bestRating = { rating: 'No', color: 'text-red-400', description: 'Too choppy' };

        spotData.points.forEach(point => {
          const pointRating = point.wakeSurfRating;
          if (pointRating.rating === 'GO!' ||
              (pointRating.rating === 'Maybe' && bestRating.rating === 'No')) {
            bestRating = pointRating;
          }
        });

        spotData.avgWindSpeed = avgWindSpeed;
        spotData.avgWakeSurfRating = bestRating;

        console.log(`${spot.name} Lake Best Rating: ${bestRating.rating} (Avg Wind: ${avgWindSpeed.toFixed(1)} mph)`);
        spotData.points.forEach(point => {
          console.log(`  - ${point.label}: ${point.windData.wind_speed} mph, Rating: ${point.wakeSurfRating.rating}`);
        });
      }

      spotGroups.push(spotData);
    }

    setCustomSpots(spotGroups);
    setLastCustomSpotUpdate(new Date());
  };

  // Function to clear custom spots
  const clearCustomSpots = () => {
    setCustomSpots([]);
  };


  const fetchWindData = async (latitude, longitude) => {
    setLoading(true);
    try {
      const apiUrl = import.meta.env.VITE_API_URL || 'http://localhost:3000/predict';
      const response = await axios.post(apiUrl, {
        lat: latitude,
        lon: longitude
      });

      const data = response.data;
      const wakeSurfRating = calculateWakeSurfRating(data.forecast_12hr);

      // Log 6-hour forecast data for debugging
      const next6Hours = data.forecast_12hr.slice(0, 6);
      const windSpeeds = next6Hours.map(h => h.wind_speed);
      const avgWind6Hr = windSpeeds.reduce((a, b) => a + b, 0) / windSpeeds.length;

      console.log(`Marker at ${latitude.toFixed(4)}, ${longitude.toFixed(4)}: Current: ${data.wind_speed} mph, 6hr avg: ${avgWind6Hr.toFixed(1)} mph, Rating: ${wakeSurfRating.rating}`);

      // Create marker data with unique ID
      const markerData = {
        ...data,
        id: `marker-${Date.now()}-${Math.random()}`
      };

      // Create custom marker with wind data
      const el = document.createElement('div');
      el.className = 'wind-marker';

      // Create marker content
      const markerContent = document.createElement('div');
      markerContent.style.cssText = `
        background: rgba(59, 130, 246, 0.95);
        padding: 4px 8px;
        border-radius: 4px;
        color: white;
        font-size: 11px;
        font-weight: bold;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.3);
        white-space: nowrap;
        display: flex;
        align-items: center;
        gap: 3px;
        position: relative;
        cursor: pointer;
      `;
      markerContent.innerHTML = `
        <span style="font-weight: bold;">${data.wind_speed}</span>
        <span style="font-size: 9px;">mph</span>
        <svg width="12" height="12" viewBox="0 0 24 24" style="transform: rotate(${data.wind_direction}deg);">
          <path d="M12 2l-7 7h4v10h6V9h4z" fill="white"/>
        </svg>
        <button class="delete-btn" style="position: absolute; top: -4px; right: -4px; background: rgba(239, 68, 68, 0.9); border: none; color: white; width: 14px; height: 14px; border-radius: 50%; cursor: pointer; font-size: 10px; display: none; align-items: center; justify-content: center;">×</button>
      `;

      el.appendChild(markerContent);

      // Add delete button handler and hover effect
      const deleteBtn = markerContent.querySelector('.delete-btn');
      deleteBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        removeMarker(markerData.id);
      });

      // Show delete button on hover
      el.addEventListener('mouseenter', () => {
        deleteBtn.style.display = 'flex';
      });
      el.addEventListener('mouseleave', () => {
        deleteBtn.style.display = 'none';
      });

      // Add click handler to show full forecast
      el.addEventListener('click', (e) => {
        e.stopPropagation(); // Prevent map click event
        if (!e.target.classList.contains('delete-btn')) {
          // Use separate forecast data to avoid changing surf ratings
          // Add coordinates to the data for the forecast modal
          setForecastData({ ...data, lat: latitude, lon: longitude });
          setShowForecast(true);
        }
      });

      const newMarker = new mapboxgl.Marker(el)
        .setLngLat([longitude, latitude])
        .addTo(map.current);

      // Store marker with its data
      newMarker.id = markerData.id;
      newMarker.data = markerData;

      setMarkers(prev => [...prev, newMarker]);
      setWindData({ ...data, lat: latitude, lon: longitude });

      // Refresh custom spots to ensure consistency
      if (customSpots.length > 0) {
        console.log('Refreshing custom spots after new marker...');
        loadCustomSpots();
      }
    } catch (error) {
      console.error('Error fetching wind data:', error);
      alert('Error fetching wind data. Please try again.');
    } finally {
      setLoading(false);
    }
  };

  const createBarChartSVG = (forecast) => {
    if (!forecast || forecast.length === 0) return '';

    const width = 180;
    const height = 40;
    const maxSpeed = Math.max(...forecast.map(f => f.wind_speed));
    const barWidth = width / forecast.length - 2;

    let svg = `<svg width="${width}" height="${height}" style="display: block;">`;

    forecast.forEach((hour, idx) => {
      const barHeight = (hour.wind_speed / maxSpeed) * (height - 12);
      const x = idx * (barWidth + 2);
      const y = height - barHeight - 10;

      svg += `
        <rect
          x="${x}"
          y="${y}"
          width="${barWidth}"
          height="${barHeight}"
          fill="rgba(255, 255, 255, 0.7)"
        />
        <text
          x="${x + barWidth / 2}"
          y="${height - 2}"
          text-anchor="middle"
          fill="white"
          font-size="9"
        >${hour.hour}h</text>
      `;
    });

    svg += '</svg>';
    return svg;
  };

  const removeMarker = (markerId) => {
    setMarkers(prev => {
      const marker = prev.find(m => m.id === markerId);
      if (marker) {
        marker.remove();
        return prev.filter(m => m.id !== markerId);
      }
      return prev;
    });
  };

  const clearAllMarkers = () => {
    markers.forEach(marker => marker.remove());
    setMarkers([]);
    setWindData(null);
  };

  return (
    <div className="relative h-screen w-full">
      <div className="absolute top-4 left-4 z-10 bg-gray-900 text-white p-4 rounded-lg shadow-lg">
        <h1 className="text-2xl font-bold mb-2">Wind Analysis Map</h1>

        {/* Region Selector */}
        <div className="mb-3">
          <label className="block text-sm mb-1">Region:</label>
          <select
            value={selectedRegion}
            onChange={(e) => handleRegionChange(e.target.value)}
            className="w-full bg-gray-800 text-white border border-gray-600 rounded px-2 py-1 text-sm"
          >
            {Object.entries(regions).map(([key, region]) => (
              <option key={key} value={key}>{region.name}</option>
            ))}
          </select>
        </div>

        <p className="text-sm mb-2">Click to add markers • Click × to delete</p>
        <div className="text-xs space-y-1">
          <div>Longitude: {lng}</div>
          <div>Latitude: {lat}</div>
          <div>Zoom: {zoom}</div>
        </div>
        {loading && (
          <div className="mt-3 text-blue-400">Loading wind data...</div>
        )}
        {windData && !loading && (
          <div className="mt-3 pt-3 border-t border-gray-700">
            <div className="font-semibold mb-2">Last Reading:</div>
            <div className="text-lg font-bold text-blue-400">
              {windData.wind_speed} {windData.unit} @ {windData.wind_direction_cardinal}
            </div>
            {/* Surf Ratings */}
            <div className="mt-2 grid grid-cols-2 gap-2">
              <div className="p-2 bg-gray-800 rounded-lg">
                <div className="text-xs text-gray-400 mb-1">Wind Surf:</div>
                <div className={`text-xl font-bold ${calculateWindSurfRating(windData.forecast_12hr).color}`}>
                  {calculateWindSurfRating(windData.forecast_12hr).rating}
                </div>
                <div className="text-xs text-gray-500 mt-1">
                  {calculateWindSurfRating(windData.forecast_12hr).description}
                </div>
              </div>
              <div className="p-2 bg-gray-800 rounded-lg">
                <div className="text-xs text-gray-400 mb-1">Wake Surf:</div>
                <div className={`text-xl font-bold ${calculateWakeSurfRating(windData.forecast_12hr).color}`}>
                  {calculateWakeSurfRating(windData.forecast_12hr).rating}
                </div>
                <div className="text-xs text-gray-500 mt-1">
                  {calculateWakeSurfRating(windData.forecast_12hr).description}
                </div>
              </div>
            </div>
            <div className="text-xs text-gray-400 mt-2">
              Elevation: {windData.elevation} ft • {windData.region}
            </div>
            <div className="flex gap-2 mt-3">
              <button
                onClick={() => {
                  setForecastData(windData);
                  setShowForecast(true);
                }}
                className="bg-blue-600 hover:bg-blue-700 px-3 py-1 rounded text-sm transition"
              >
                Full Forecast
              </button>
              {markers.length > 0 && (
                <button
                  onClick={clearAllMarkers}
                  className="bg-red-600 hover:bg-red-700 px-3 py-1 rounded text-sm transition"
                >
                  Clear All
                </button>
              )}
            </div>
          </div>
        )}
        {markers.length > 0 && (
          <div className="mt-2 text-xs text-gray-400">
            {markers.length} marker{markers.length !== 1 ? 's' : ''} on map
          </div>
        )}
      </div>

      <div className="absolute top-4 right-4 z-10 space-y-4">
        <div className="bg-gray-900 text-white p-4 rounded-lg shadow-lg max-w-xs">
          <h2 className="text-lg font-bold mb-2">Map Controls</h2>
          <div className="space-y-2">
            <button
              onClick={() => {
                map.current.setStyle('mapbox://styles/mapbox/satellite-streets-v12');
              }}
              className="w-full bg-blue-600 hover:bg-blue-700 px-3 py-1 rounded text-sm transition"
            >
              Satellite View
            </button>
            <button
              onClick={() => {
                map.current.setStyle('mapbox://styles/mapbox/outdoors-v12');
              }}
              className="w-full bg-green-600 hover:bg-green-700 px-3 py-1 rounded text-sm transition"
            >
              Terrain View
            </button>
            <button
              onClick={() => {
                map.current.setStyle('mapbox://styles/mapbox/dark-v11');
              }}
              className="w-full bg-gray-600 hover:bg-gray-700 px-3 py-1 rounded text-sm transition"
            >
              Dark View
            </button>
          </div>
        </div>

        <div className="bg-gray-900 text-white p-4 rounded-lg shadow-lg max-w-xs">
          <h2 className="text-lg font-bold mb-2">Instructions</h2>
          <ul className="text-sm space-y-1">
            <li>• Click any location to add marker</li>
            <li>• Click × on marker to delete it</li>
            <li>• Graph shows 12hr forecast</li>
            <li>• Click marker for full details</li>
            <li>• Coverage: Texas & Utah</li>
            <li>• Red dots: Weather stations</li>
            <li>• Wind Surf: High wind rating</li>
            <li>• Wake Surf: Low wind rating</li>
          </ul>
        </div>
      </div>

      {/* Compact Wake Surf Spots - Bottom Left Corner */}
      {customSpots.length > 0 && (
        <div className="absolute bottom-4 left-4 z-10 bg-gray-900 text-white rounded-lg shadow-lg">
          <div className="p-3">
            <h2 className="text-sm font-bold mb-2">Wake Surf Spots</h2>
            <div className="space-y-2">
              {customSpots.map((spot) => (
                <div key={spot.id} className="bg-gray-800 rounded p-2">
                  <div
                    className="flex items-center justify-between cursor-pointer"
                    onClick={() => setExpandedSpot(expandedSpot === spot.id ? null : spot.id)}
                  >
                    <div className="flex-1">
                      <h3 className="text-sm font-semibold">{spot.name}</h3>
                      <p className="text-xs text-gray-400">
                        {spot.avgWindSpeed?.toFixed(1)} mph avg
                      </p>
                    </div>
                    <div className="flex items-center gap-2">
                      <div className={`text-sm font-bold ${spot.avgWakeSurfRating?.color || 'text-gray-400'}`}>
                        {spot.avgWakeSurfRating?.rating || 'N/A'}
                      </div>
                      <svg
                        className={`w-4 h-4 transition-transform ${
                          expandedSpot === spot.id ? 'rotate-180' : ''
                        }`}
                        fill="none"
                        stroke="currentColor"
                        viewBox="0 0 24 24"
                      >
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
                      </svg>
                    </div>
                  </div>

                  {/* Expanded Details */}
                  {expandedSpot === spot.id && (
                    <div className="mt-2 pt-2 border-t border-gray-700">
                      <div className="space-y-2">
                        {spot.points.map((point, idx) => (
                          <div key={idx} className="flex items-center justify-between text-xs">
                            <span className="text-gray-300">{point.label}</span>
                            <div className="flex items-center gap-2">
                              <span className="text-gray-400">{point.windData.wind_speed} mph</span>
                              <span className={`font-semibold ${point.wakeSurfRating.color}`}>
                                {point.wakeSurfRating.rating}
                              </span>
                              <button
                                onClick={(e) => {
                                  e.stopPropagation();
                                  map.current.flyTo({
                                    center: [point.lon, point.lat],
                                    zoom: 14,
                                    duration: 1500
                                  });
                                }}
                                className="bg-blue-600 hover:bg-blue-700 px-1 py-0.5 rounded text-xs transition"
                              >
                                View
                              </button>
                            </div>
                          </div>
                        ))}
                      </div>
                      <div className="mt-2 text-xs text-gray-500">
                        {spot.avgWakeSurfRating?.description || 'Check individual points'}
                      </div>
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>
          <div className="px-3 pb-2">
            <div className="text-xs text-gray-500">
              Updates every 30s • Last: {lastCustomSpotUpdate ?
                lastCustomSpotUpdate.toLocaleTimeString('en-US', {
                  hour: 'numeric',
                  minute: '2-digit',
                  second: '2-digit',
                  hour12: true
                }) : 'Loading...'
              }
            </div>
          </div>
        </div>
      )}

      <div ref={mapContainer} className="h-full w-full" />

      {showForecast && forecastData && (
        <ForecastModal
          data={forecastData}
          onClose={() => setShowForecast(false)}
        />
      )}
    </div>
  );
}

// Utility function to convert wind direction degrees to cardinal directions
function degreesToCardinal(degrees) {
  const directions = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW'];
  const index = Math.round(degrees / 22.5) % 16;
  return directions[index];
}

export default App;