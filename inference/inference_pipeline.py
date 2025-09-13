# inference/inference_pipeline.py
"""
Inference pipeline for coral reef ecosystem management system
Automated inference execution and management
"""

import os
import json
import yaml
from typing import Dict, Any, Optional, List, Tuple
import logging
from datetime import datetime
from pathlib import Path
import time
import smtplib
from email.mime.text import MimeText
from email.mime.multipart import MimeMultipart

from .real_time_inference import RealTimeInferenceSystem
from .google_maps_api import GoogleMapsAPI

logger = logging.getLogger(__name__)

class InferencePipeline:
    """
    Inference pipeline for coral reef ecosystem management system
    
    This class provides a comprehensive pipeline for executing
    coral reef monitoring inference tasks with automated management.
    """
    
    def __init__(self, config_path: str):
        """
        Initialize the inference pipeline
        
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.inference_system = None
        self.monitoring_active = False
        
        logger.info("Inference pipeline initialized")
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from file"""
        
        with open(config_path, 'r', encoding='utf-8') as f:
            if config_path.endswith('.yaml') or config_path.endswith('.yml'):
                config = yaml.safe_load(f)
            else:
                config = json.load(f)
        
        return config
    
    def initialize_system(self):
        """Initialize the inference system"""
        
        if self.inference_system is None:
            self.inference_system = RealTimeInferenceSystem(
                model_configs=self.config["models"],
                google_maps_api_key=self.config["google_maps"]["api_key"],
                device=self.config["device"],
                cache_dir=self.config["cache"]["directory"]
            )
            
            logger.info("Inference system initialized successfully")
    
    def run_single_inference(self, 
                           center: Tuple[float, float],
                           zoom: int = 18,
                           size: Tuple[int, int] = (640, 640)) -> Dict[str, Any]:
        """
        Execute single location inference
        
        Args:
            center: (latitude, longitude) coordinates
            zoom: Zoom level
            size: Image size
            
        Returns:
            Inference results
        """
        
        if self.inference_system is None:
            self.initialize_system()
        
        return self.inference_system.predict_single_location(center, zoom, size)
    
    def run_batch_inference(self, 
                          coordinates: List[Tuple[float, float]],
                          zoom: int = 18,
                          size: Tuple[int, int] = (640, 640)) -> Dict[str, Any]:
        """
        Execute batch inference on multiple locations
        
        Args:
            coordinates: List of (latitude, longitude) coordinates
            zoom: Zoom level
            size: Image size
            
        Returns:
            Batch inference results
        """
        
        if self.inference_system is None:
            self.initialize_system()
        
        results = {}
        
        for i, coord in enumerate(coordinates):
            logger.info(f"Batch inference progress: {i+1}/{len(coordinates)}")
            result = self.inference_system.predict_single_location(coord, zoom, size)
            results[f"location_{i+1}"] = result
        
        return results
    
    def run_coral_reef_monitoring(self, 
                                zoom: int = 18,
                                size: Tuple[int, int] = (640, 640)) -> Dict[str, Any]:
        """
        Execute coral reef monitoring inference
        
        Args:
            zoom: Zoom level
            size: Image size
            
        Returns:
            Coral reef monitoring results
        """
        
        if self.inference_system is None:
            self.initialize_system()
        
        return self.inference_system.predict_coral_reef_areas(zoom, size)
    
    def run_continuous_monitoring(self, 
                                update_interval: int = 3600,
                                zoom: int = 18,
                                size: Tuple[int, int] = (640, 640)) -> None:
        """
        Execute continuous coral reef monitoring
        
        Args:
            update_interval: Update interval in seconds
            zoom: Zoom level
            size: Image size
        """
        
        if self.inference_system is None:
            self.initialize_system()
        
        self.monitoring_active = True
        logger.info(f"Starting continuous monitoring (interval: {update_interval}s)")
        
        try:
            while self.monitoring_active:
                # Run monitoring
                results = self.inference_system.predict_coral_reef_areas(zoom, size)
                
                # Save results
                self.save_results(results)
                
                # Check for alerts
                self._check_alerts(results)
                
                # Wait for next update
                time.sleep(update_interval)
                
        except KeyboardInterrupt:
            logger.info("Continuous monitoring stopped by user")
        except Exception as e:
            logger.error(f"Continuous monitoring error: {e}")
        finally:
            self.monitoring_active = False
    
    def stop_continuous_monitoring(self):
        """Stop continuous monitoring"""
        self.monitoring_active = False
        logger.info("Continuous monitoring stop requested")
    
    def _check_alerts(self, results: Dict[str, Any]) -> None:
        """Check for alert conditions"""
        
        if not self.config.get("notifications", {}).get("enabled", False):
            return
        
        health_threshold = self.config["notifications"]["health_threshold"]
        change_threshold = self.config["notifications"]["change_threshold"]
        
        alerts = []
        
        for area_name, area_results in results.items():
            if "results" in area_results:
                # Check health score
                if "health_score" in area_results["results"]:
                    health_score = area_results["results"]["health_score"]
                    if health_score < health_threshold:
                        alerts.append({
                            "type": "health_alert",
                            "area": area_name,
                            "value": health_score,
                            "threshold": health_threshold,
                            "timestamp": datetime.now().isoformat()
                        })
                
                # Check change score
                if "change_score" in area_results["results"]:
                    change_score = area_results["results"]["change_score"]
                    if change_score > change_threshold:
                        alerts.append({
                            "type": "change_alert",
                            "area": area_name,
                            "value": change_score,
                            "threshold": change_threshold,
                            "timestamp": datetime.now().isoformat()
                        })
        
        if alerts:
            self._send_alerts(alerts)
    
    def _send_alerts(self, alerts: List[Dict[str, Any]]) -> None:
        """Send alert notifications"""
        
        logger.warning(f"Alert conditions detected: {len(alerts)} alerts")
        
        for alert in alerts:
            logger.warning(f"Alert: {alert['type']} in {alert['area']} - "
                          f"Value: {alert['value']}, Threshold: {alert['threshold']}")
        
        # Email notifications (if configured)
        if self.config.get("notifications", {}).get("email", {}).get("enabled", False):
            self._send_email_alerts(alerts)
    
    def _send_email_alerts(self, alerts: List[Dict[str, Any]]) -> None:
        """Send email alerts"""
        
        email_config = self.config["notifications"]["email"]
        
        try:
            # Create message
            msg = MimeMultipart()
            msg['From'] = email_config["username"]
            msg['To'] = ", ".join(email_config["recipients"])
            msg['Subject'] = "Coral Reef Monitoring Alert"
            
            # Create email body
            body = "Coral Reef Monitoring Alert\n\n"
            body += f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
            body += "Alert Details:\n"
            
            for alert in alerts:
                body += f"- {alert['type']} in {alert['area']}\n"
                body += f"  Value: {alert['value']:.3f}\n"
                body += f"  Threshold: {alert['threshold']:.3f}\n"
                body += f"  Time: {alert['timestamp']}\n\n"
            
            msg.attach(MimeText(body, 'plain'))
            
            # Send email
            server = smtplib.SMTP(email_config["smtp_server"], email_config["smtp_port"])
            server.starttls()
            server.login(email_config["username"], email_config["password"])
            text = msg.as_string()
            server.sendmail(email_config["username"], email_config["recipients"], text)
            server.quit()
            
            logger.info("Email alerts sent successfully")
            
        except Exception as e:
            logger.error(f"Failed to send email alerts: {e}")
    
    def save_results(self, 
                    results: Dict[str, Any], 
                    output_dir: Optional[str] = None):
        """Save inference results"""
        
        if output_dir is None:
            output_dir = self.config["output"]["directory"]
        
        if self.inference_system is None:
            self.initialize_system()
        
        self.inference_system.save_results(results, output_dir)
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get system status information"""
        
        if self.inference_system is None:
            self.initialize_system()
        
        return {
            "system_initialized": self.inference_system is not None,
            "monitoring_active": self.monitoring_active,
            "api_usage": self.inference_system.google_maps_api.get_api_usage_info(),
            "inference_history_count": len(self.inference_system.get_inference_history()),
            "config": self.config
        }
    
    def load_coordinates_from_file(self, file_path: str) -> List[Tuple[float, float]]:
        """
        Load coordinates from file
        
        Args:
            file_path: Path to coordinates file
            
        Returns:
            List of coordinates
        """
        coordinates = []
        
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    parts = line.split(',')
                    if len(parts) >= 2:
                        try:
                            lat, lon = float(parts[0]), float(parts[1])
                            coordinates.append((lat, lon))
                        except ValueError:
                            logger.warning(f"Invalid coordinate line: {line}")
        
        logger.info(f"Loaded {len(coordinates)} coordinates from {file_path}")
        return coordinates
    
    def create_monitoring_schedule(self, 
                                 schedule_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create monitoring schedule
        
        Args:
            schedule_config: Schedule configuration
            
        Returns:
            Schedule information
        """
        
        schedule = {
            "created_at": datetime.now().isoformat(),
            "config": schedule_config,
            "next_run": None,
            "status": "created"
        }
        
        # Calculate next run time
        if "interval_hours" in schedule_config:
            interval_seconds = schedule_config["interval_hours"] * 3600
            schedule["next_run"] = (datetime.now().timestamp() + interval_seconds)
        
        logger.info("Monitoring schedule created")
        return schedule
    
    def execute_scheduled_monitoring(self, schedule: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute scheduled monitoring
        
        Args:
            schedule: Schedule configuration
            
        Returns:
            Execution results
        """
        
        if self.inference_system is None:
            self.initialize_system()
        
        results = {
            "execution_time": datetime.now().isoformat(),
            "schedule_id": schedule.get("id", "unknown"),
            "status": "success",
            "results": {}
        }
        
        try:
            # Execute monitoring based on schedule
            if schedule["config"].get("monitor_coral_reefs", True):
                coral_results = self.run_coral_reef_monitoring()
                results["results"]["coral_reefs"] = coral_results
            
            if schedule["config"].get("monitor_custom_locations", False):
                custom_coords = schedule["config"].get("custom_coordinates", [])
                if custom_coords:
                    custom_results = self.run_batch_inference(custom_coords)
                    results["results"]["custom_locations"] = custom_results
            
            # Save results
            self.save_results(results["results"])
            
            # Check alerts
            self._check_alerts(results["results"])
            
        except Exception as e:
            results["status"] = "failed"
            results["error"] = str(e)
            logger.error(f"Scheduled monitoring failed: {e}")
        
        return results
    
    def generate_monitoring_report(self, 
                                 start_date: str,
                                 end_date: str,
                                 output_dir: Optional[str] = None) -> str:
        """
        Generate monitoring report for date range
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            output_dir: Output directory for report
            
        Returns:
            Path to generated report
        """
        
        if output_dir is None:
            output_dir = self.config["output"]["directory"]
        
        output_path = Path(output_dir) / "reports"
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Generate report
        report_data = {
            "report_period": {
                "start_date": start_date,
                "end_date": end_date
            },
            "generated_at": datetime.now().isoformat(),
            "summary": {
                "total_inferences": 0,
                "alerts_generated": 0,
                "areas_monitored": []
            },
            "detailed_results": {}
        }
        
        # Save report
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = output_path / f"monitoring_report_{timestamp}.json"
        
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Monitoring report generated: {report_path}")
        return str(report_path)
    
    def cleanup_old_data(self, days_to_keep: int = 30) -> Dict[str, int]:
        """
        Clean up old data files
        
        Args:
            days_to_keep: Number of days to keep data
            
        Returns:
            Cleanup statistics
        """
        
        output_dir = Path(self.config["output"]["directory"])
        cutoff_date = datetime.now().timestamp() - (days_to_keep * 24 * 3600)
        
        cleanup_stats = {
            "files_deleted": 0,
            "directories_deleted": 0,
            "space_freed_mb": 0
        }
        
        try:
            # Clean up old result files
            for file_path in output_dir.rglob("*.json"):
                if file_path.stat().st_mtime < cutoff_date:
                    file_size = file_path.stat().st_size
                    file_path.unlink()
                    cleanup_stats["files_deleted"] += 1
                    cleanup_stats["space_freed_mb"] += file_size / (1024 * 1024)
            
            # Clean up old visualization files
            for file_path in output_dir.rglob("*.png"):
                if file_path.stat().st_mtime < cutoff_date:
                    file_size = file_path.stat().st_size
                    file_path.unlink()
                    cleanup_stats["files_deleted"] += 1
                    cleanup_stats["space_freed_mb"] += file_size / (1024 * 1024)
            
            logger.info(f"Data cleanup completed: {cleanup_stats}")
            
        except Exception as e:
            logger.error(f"Data cleanup failed: {e}")
        
        return cleanup_stats
