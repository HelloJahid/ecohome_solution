"""
Tools for EcoHome Energy Advisor Agent
"""
import os
import json
import random
from datetime import datetime, timedelta
from typing import Dict, Any
from langchain_core.tools import tool
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from models.energy import DatabaseManager

# Initialize database manager
db_manager = DatabaseManager()

# Shared helper: Vocareum-compatible embeddings configuration
def _get_embeddings() -> OpenAIEmbeddings:
    """Create an OpenAIEmbeddings instance configured for the Vocareum proxy."""
    return OpenAIEmbeddings(
        base_url=os.getenv("OPENAI_BASE_URL", "https://openai.vocareum.com/v1"),
        api_key=os.getenv("VOCAREUM_API_KEY") or os.getenv("OPENAI_API_KEY"),
    )


@tool
def get_weather_forecast(location: str, days: int = 3) -> Dict[str, Any]:
    """
    Get weather forecast for a specific location and number of days.

    Args:
        location (str): Location to get weather for (e.g., "San Francisco, CA")
        days (int): Number of days to forecast (1-7)

    Returns:
        Dict[str, Any]: Weather forecast data including current conditions,
        hourly forecasts (with solar irradiance for solar generation
        prediction), and daily summaries.
    """
    try:
        days = max(1, min(int(days), 7))

        # Seed the generator with location+date so forecasts are stable
        # within a day (repeated calls return consistent data)
        random.seed(f"{location}-{datetime.now().strftime('%Y-%m-%d')}")

        conditions = ["sunny", "partly_cloudy", "cloudy", "rainy"]
        condition_weights = [0.4, 0.3, 0.2, 0.1]
        # Impact of each condition on solar irradiance
        irradiance_multiplier = {
            "sunny": 1.0, "partly_cloudy": 0.65, "cloudy": 0.35, "rainy": 0.15
        }

        def hourly_entries(day_condition: str, day_offset: int):
            entries = []
            base_temp = random.uniform(12, 22)  # daily base temperature in C
            for hour in range(24):
                # Temperature curve: coolest ~5am, warmest ~3pm
                temp = base_temp + 6 * max(0, 1 - abs(hour - 15) / 9) - 2 * max(0, 1 - abs(hour - 5) / 5)
                # Solar irradiance: bell curve peaking at noon, zero at night
                if 6 <= hour <= 18:
                    hour_factor = max(0.0, 1 - abs(hour - 12) / 6)
                    irradiance = round(950 * hour_factor * irradiance_multiplier[day_condition], 1)
                else:
                    irradiance = 0.0
                entries.append({
                    "day": day_offset,
                    "hour": hour,
                    "temperature_c": round(temp + random.uniform(-1, 1), 1),
                    "condition": day_condition,
                    "solar_irradiance": irradiance,
                    "humidity": round(random.uniform(40, 80), 1),
                    "wind_speed": round(random.uniform(2, 20), 1),
                })
            return entries

        daily = []
        hourly = []
        for day_offset in range(days):
            day_condition = random.choices(conditions, weights=condition_weights)[0]
            day_hours = hourly_entries(day_condition, day_offset)
            hourly.extend(day_hours)
            date_str = (datetime.now() + timedelta(days=day_offset)).strftime("%Y-%m-%d")
            daily.append({
                "day": day_offset,
                "date": date_str,
                "condition": day_condition,
                "max_temperature_c": max(h["temperature_c"] for h in day_hours),
                "min_temperature_c": min(h["temperature_c"] for h in day_hours),
                "peak_solar_irradiance": max(h["solar_irradiance"] for h in day_hours),
                "best_solar_hours": [h["hour"] for h in day_hours if h["solar_irradiance"] >= 400],
            })

        current_condition = daily[0]["condition"]
        forecast = {
            "location": location,
            "forecast_days": days,
            "current": {
                "temperature_c": hourly[datetime.now().hour]["temperature_c"],
                "condition": current_condition,
                "humidity": hourly[datetime.now().hour]["humidity"],
                "wind_speed": hourly[datetime.now().hour]["wind_speed"],
            },
            "hourly": hourly,
            "daily": daily,
        }
        return forecast
    except Exception as e:
        return {"error": f"Failed to get weather forecast: {str(e)}"}

@tool
def get_electricity_prices(date: str = None) -> Dict[str, Any]:
    """
    Get electricity prices for a specific date or current day.

    Args:
        date (str): Date in YYYY-MM-DD format (defaults to today)

    Returns:
        Dict[str, Any]: Time-of-use electricity pricing data with hourly
        rates, peak/off-peak periods, and demand charges.
    """
    try:
        if date is None:
            date = datetime.now().strftime("%Y-%m-%d")

        # Seed with the date so prices are stable for repeated queries
        random.seed(f"prices-{date}")

        # Base price per kWh with small day-to-day variation
        base_price = 0.12 + random.uniform(-0.01, 0.01)

        hourly_rates = []
        for hour in range(24):
            # Peak period between 6:00 and 22:00, off-peak overnight.
            # Super-peak (highest demand) in the late afternoon/evening.
            if 17 <= hour <= 20:
                period = "super_peak"
                multiplier = 2.5
                demand_charge = round(random.uniform(3.0, 5.0), 2)
            elif 6 <= hour < 22:
                period = "peak"
                multiplier = 1.6
                demand_charge = round(random.uniform(1.0, 2.5), 2)
            else:
                period = "off_peak"
                multiplier = 0.7
                demand_charge = 0  # demand_charge is 0 if off-peak

            rate = round(base_price * multiplier + random.uniform(-0.005, 0.005), 4)
            hourly_rates.append({
                "hour": hour,
                "rate": rate,
                "period": period,
                "demand_charge": demand_charge,
            })

        cheapest = min(hourly_rates, key=lambda h: h["rate"])
        most_expensive = max(hourly_rates, key=lambda h: h["rate"])

        prices = {
            "date": date,
            "pricing_type": "time_of_use",
            "currency": "USD",
            "unit": "per_kWh",
            "hourly_rates": hourly_rates,
            "summary": {
                "off_peak_hours": [h["hour"] for h in hourly_rates if h["period"] == "off_peak"],
                "peak_hours": [h["hour"] for h in hourly_rates if h["period"] in ("peak", "super_peak")],
                "cheapest_hour": cheapest["hour"],
                "cheapest_rate": cheapest["rate"],
                "most_expensive_hour": most_expensive["hour"],
                "most_expensive_rate": most_expensive["rate"],
            },
        }
        return prices
    except Exception as e:
        return {"error": f"Failed to get electricity prices: {str(e)}"}

@tool
def query_energy_usage(start_date: str, end_date: str, device_type: str = None) -> Dict[str, Any]:
    """
    Query energy usage data from the database for a specific date range.
    
    Args:
        start_date (str): Start date in YYYY-MM-DD format
        end_date (str): End date in YYYY-MM-DD format
        device_type (str): Optional device type filter (e.g., "EV", "HVAC", "appliance")
    
    Returns:
        Dict[str, Any]: Energy usage data with consumption details
    """
    try:
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)
        
        records = db_manager.get_usage_by_date_range(start_dt, end_dt)
        
        if device_type:
            records = [r for r in records if r.device_type == device_type]
        
        usage_data = {
            "start_date": start_date,
            "end_date": end_date,
            "device_type": device_type,
            "total_records": len(records),
            "total_consumption_kwh": round(sum(r.consumption_kwh for r in records), 2),
            "total_cost_usd": round(sum(r.cost_usd or 0 for r in records), 2),
            "records": []
        }
        
        for record in records:
            usage_data["records"].append({
                "timestamp": record.timestamp.isoformat(),
                "consumption_kwh": record.consumption_kwh,
                "device_type": record.device_type,
                "device_name": record.device_name,
                "cost_usd": record.cost_usd
            })
        
        return usage_data
    except Exception as e:
        return {"error": f"Failed to query energy usage: {str(e)}"}

@tool
def query_solar_generation(start_date: str, end_date: str) -> Dict[str, Any]:
    """
    Query solar generation data from the database for a specific date range.
    
    Args:
        start_date (str): Start date in YYYY-MM-DD format
        end_date (str): End date in YYYY-MM-DD format
    
    Returns:
        Dict[str, Any]: Solar generation data with production details
    """
    try:
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)
        
        records = db_manager.get_generation_by_date_range(start_dt, end_dt)
        
        generation_data = {
            "start_date": start_date,
            "end_date": end_date,
            "total_records": len(records),
            "total_generation_kwh": round(sum(r.generation_kwh for r in records), 2),
            "average_daily_generation": round(sum(r.generation_kwh for r in records) / max(1, (end_dt - start_dt).days), 2),
            "records": []
        }
        
        for record in records:
            generation_data["records"].append({
                "timestamp": record.timestamp.isoformat(),
                "generation_kwh": record.generation_kwh,
                "weather_condition": record.weather_condition,
                "temperature_c": record.temperature_c,
                "solar_irradiance": record.solar_irradiance
            })
        
        return generation_data
    except Exception as e:
        return {"error": f"Failed to query solar generation: {str(e)}"}

@tool
def get_recent_energy_summary(hours: int = 24) -> Dict[str, Any]:
    """
    Get a summary of recent energy usage and solar generation.
    
    Args:
        hours (int): Number of hours to look back (default 24)
    
    Returns:
        Dict[str, Any]: Summary of recent energy data
    """
    try:
        usage_records = db_manager.get_recent_usage(hours)
        generation_records = db_manager.get_recent_generation(hours)
        
        summary = {
            "time_period_hours": hours,
            "usage": {
                "total_consumption_kwh": round(sum(r.consumption_kwh for r in usage_records), 2),
                "total_cost_usd": round(sum(r.cost_usd or 0 for r in usage_records), 2),
                "device_breakdown": {}
            },
            "generation": {
                "total_generation_kwh": round(sum(r.generation_kwh for r in generation_records), 2),
                "average_weather": "sunny" if generation_records else "unknown"
            }
        }
        
        # Calculate device breakdown
        for record in usage_records:
            device = record.device_type or "unknown"
            if device not in summary["usage"]["device_breakdown"]:
                summary["usage"]["device_breakdown"][device] = {
                    "consumption_kwh": 0,
                    "cost_usd": 0,
                    "records": 0
                }
            summary["usage"]["device_breakdown"][device]["consumption_kwh"] += record.consumption_kwh
            summary["usage"]["device_breakdown"][device]["cost_usd"] += record.cost_usd or 0
            summary["usage"]["device_breakdown"][device]["records"] += 1
        
        # Round the breakdown values
        for device_data in summary["usage"]["device_breakdown"].values():
            device_data["consumption_kwh"] = round(device_data["consumption_kwh"], 2)
            device_data["cost_usd"] = round(device_data["cost_usd"], 2)
        
        return summary
    except Exception as e:
        return {"error": f"Failed to get recent energy summary: {str(e)}"}

@tool
def search_energy_tips(query: str, max_results: int = 5) -> Dict[str, Any]:
    """
    Search for energy-saving tips and best practices using RAG.
    
    Args:
        query (str): Search query for energy tips
        max_results (int): Maximum number of results to return
    
    Returns:
        Dict[str, Any]: Relevant energy tips and best practices
    """
    try:
        # Initialize vector store if it doesn't exist
        persist_directory = "data/vectorstore"
        if not os.path.exists(persist_directory):
            os.makedirs(persist_directory)
        
        # Load and split documents if vector store doesn't exist
        if not os.path.exists(os.path.join(persist_directory, "chroma.sqlite3")):
            # Load ALL .txt documents from the documents folder
            documents = []
            documents_dir = "data/documents"
            if os.path.exists(documents_dir):
                for filename in sorted(os.listdir(documents_dir)):
                    if filename.endswith(".txt"):
                        loader = TextLoader(os.path.join(documents_dir, filename))
                        docs = loader.load()
                        documents.extend(docs)
            
            # Split documents
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            splits = text_splitter.split_documents(documents)
            
            # Create vector store
            embeddings = _get_embeddings()
            vectorstore = Chroma.from_documents(
                documents=splits,
                embedding=embeddings,
                persist_directory=persist_directory
            )
        else:
            # Load existing vector store
            embeddings = _get_embeddings()
            vectorstore = Chroma(
                persist_directory=persist_directory,
                embedding_function=embeddings
            )
        
        # Search for relevant documents
        docs = vectorstore.similarity_search(query, k=max_results)
        
        results = {
            "query": query,
            "total_results": len(docs),
            "tips": []
        }
        
        for i, doc in enumerate(docs):
            results["tips"].append({
                "rank": i + 1,
                "content": doc.page_content,
                "source": doc.metadata.get("source", "unknown"),
                "relevance_score": "high" if i < 2 else "medium" if i < 4 else "low"
            })
        
        return results
    except Exception as e:
        return {"error": f"Failed to search energy tips: {str(e)}"}

@tool
def calculate_energy_savings(device_type: str, current_usage_kwh: float, 
                           optimized_usage_kwh: float, price_per_kwh: float = 0.12) -> Dict[str, Any]:
    """
    Calculate potential energy savings from optimization.
    
    Args:
        device_type (str): Type of device being optimized
        current_usage_kwh (float): Current energy usage in kWh
        optimized_usage_kwh (float): Optimized energy usage in kWh
        price_per_kwh (float): Price per kWh (default 0.12)
    
    Returns:
        Dict[str, Any]: Savings calculation results
    """
    savings_kwh = current_usage_kwh - optimized_usage_kwh
    savings_usd = savings_kwh * price_per_kwh
    savings_percentage = (savings_kwh / current_usage_kwh) * 100 if current_usage_kwh > 0 else 0
    
    return {
        "device_type": device_type,
        "current_usage_kwh": current_usage_kwh,
        "optimized_usage_kwh": optimized_usage_kwh,
        "savings_kwh": round(savings_kwh, 2),
        "savings_usd": round(savings_usd, 2),
        "savings_percentage": round(savings_percentage, 1),
        "price_per_kwh": price_per_kwh,
        "annual_savings_usd": round(savings_usd * 365, 2)
    }


TOOL_KIT = [
    get_weather_forecast,
    get_electricity_prices,
    query_energy_usage,
    query_solar_generation,
    get_recent_energy_summary,
    search_energy_tips,
    calculate_energy_savings
]
