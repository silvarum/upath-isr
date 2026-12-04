#include <chrono>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <utility>

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <nav2_core/planner_exceptions.hpp>
#include <nav2_navfn_planner/navfn_planner.hpp>
#include <nlohmann/json.hpp>
#include <pluginlib/class_list_macros.hpp>

namespace navfn_timing
{
// All planning is delegated to the NavFn library shipped with ROS Jazzy.
class TimedNavfnPlanner : public nav2_navfn_planner::NavfnPlanner
{
  using Clock = std::chrono::steady_clock;
  using Json = nlohmann::json;
  rclcpp_lifecycle::LifecycleNode::SharedPtr timing_node_;
  rclcpp_lifecycle::LifecyclePublisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diagnostics_;
  std::ofstream calls_;
  std::string timing_name_;
  unsigned long long sequence_{0};

  void record(const Clock::time_point begin, const Clock::time_point end,
    const std::string & outcome, const geometry_msgs::msg::PoseStamped & start,
    const geometry_msgs::msg::PoseStamped & goal, size_t poses,
    const std::string & error = "") noexcept
  {
    try {
      const auto ms = std::chrono::duration<double, std::milli>(end - begin).count();
      Json values = {{"sequence", ++sequence_}, {"plugin_total_time_ms", ms},
        {"outcome", outcome}, {"path_poses", poses}, {"error", error},
        {"start_xy", {start.pose.position.x, start.pose.position.y}},
        {"goal_xy", {goal.pose.position.x, goal.pose.position.y}}};
      const std::string state = outcome == "success" ? "navfn" : outcome;
      // This durable log also covers calls whose diagnostics arrive after the
      // navigation action result. File I/O and publication are outside timing.
      calls_ << Json({{"state", state}, {"values", values}}).dump() << '\n';
      calls_.flush();
      if (!calls_) {
        RCLCPP_ERROR(timing_node_->get_logger(), "Cannot persist NavFn timing");
      }
      if (!diagnostics_ || !diagnostics_->is_activated()) {return;}
      diagnostic_msgs::msg::DiagnosticArray message;
      message.header.stamp = timing_node_->now();
      diagnostic_msgs::msg::DiagnosticStatus status;
      status.name = timing_name_;
      status.hardware_id = "cpu";
      status.message = state;
      status.level = outcome == "error" ? 2 : 0;
      for (auto it = values.begin(); it != values.end(); ++it) {
        diagnostic_msgs::msg::KeyValue value;
        value.key = it.key(); value.value = it.value().dump();
        status.values.push_back(value);
      }
      message.status.push_back(status);
      diagnostics_->publish(message);
    } catch (...) {
      // Instrumentation must not replace NavFn's result or exception.
      RCLCPP_ERROR(timing_node_->get_logger(), "NavFn timing output failed");
    }
  }

public:
  void configure(const rclcpp_lifecycle::LifecycleNode::WeakPtr & parent,
    std::string name, std::shared_ptr<tf2_ros::Buffer> tf,
    std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros) override
  {
    nav2_navfn_planner::NavfnPlanner::configure(parent, name, tf, costmap_ros);
    timing_node_ = parent.lock();
    timing_name_ = std::move(name);
    const char * run_dir = std::getenv("RUN_DIR");
    if (!run_dir) {throw std::runtime_error("RUN_DIR is required for NavFn timing");}
    calls_.open(std::string(run_dir) + "/navfn_calls.jsonl", std::ios::app);
    if (!calls_) {throw std::runtime_error("Cannot open NavFn timing log");}
    diagnostics_ = timing_node_->create_publisher<diagnostic_msgs::msg::DiagnosticArray>(
      timing_name_ + "/diagnostics", 100);
  }

  void activate() override
  {
    nav2_navfn_planner::NavfnPlanner::activate();
    diagnostics_->on_activate();
  }

  void deactivate() override
  {
    diagnostics_->on_deactivate();
    nav2_navfn_planner::NavfnPlanner::deactivate();
  }

  void cleanup() override
  {
    diagnostics_.reset();
    calls_.close();
    timing_node_.reset();
    nav2_navfn_planner::NavfnPlanner::cleanup();
  }

  nav_msgs::msg::Path createPlan(const geometry_msgs::msg::PoseStamped & start,
    const geometry_msgs::msg::PoseStamped & goal,
    std::function<bool()> cancel_checker) override
  {
    const auto begin = Clock::now();
    try {
      auto path = nav2_navfn_planner::NavfnPlanner::createPlan(start, goal, cancel_checker);
      const auto end = Clock::now();
      record(begin, end, "success", start, goal, path.poses.size());
      return path;
    } catch (const nav2_core::PlannerCancelled & exc) {
      const auto end = Clock::now();
      record(begin, end, "canceled", start, goal, 0, exc.what());
      throw;
    } catch (const std::exception & exc) {
      const auto end = Clock::now();
      record(begin, end, "error", start, goal, 0, exc.what());
      throw;
    } catch (...) {
      const auto end = Clock::now();
      record(begin, end, "error", start, goal, 0, "non-standard exception");
      throw;
    }
  }
};
}  // namespace navfn_timing

PLUGINLIB_EXPORT_CLASS(navfn_timing::TimedNavfnPlanner, nav2_core::GlobalPlanner)
