#include <nav2_core/global_planner.hpp>
#include <nav2_core/planner_exceptions.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <ament_index_cpp/get_package_prefix.hpp>
#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <nlohmann/json.hpp>
#include "upath_nav2_planner/astar_core.hpp"
#include <sys/socket.h>
#include <sys/wait.h>
#include <spawn.h>
#include <poll.h>
#include <unistd.h>
#include <signal.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string_view>
#include <vector>
extern char ** environ;

namespace upath_nav2_planner {
using Json = nlohmann::json;

std::vector<std::uint8_t> decodeBase64(const std::string & encoded) {
  if (encoded.size() % 4 != 0) {
    throw nav2_core::PlannerException("Invalid UPath factor encoding length");
  }
  constexpr char alphabet[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::vector<std::uint8_t> decoded;
  decoded.reserve(encoded.size() / 4 * 3);
  for (size_t i = 0; i < encoded.size(); i += 4) {
    const bool last = i + 4 == encoded.size();
    const bool pad2 = encoded[i + 2] == '=';
    const bool pad3 = encoded[i + 3] == '=';
    if ((!last && (pad2 || pad3)) || (pad2 && !pad3)) {
      throw nav2_core::PlannerException("Invalid UPath factor encoding padding");
    }
    std::uint32_t block = 0;
    for (size_t j = 0; j < 4; ++j) {
      const auto index = std::string_view(alphabet).find(encoded[i + j]);
      if (index == std::string_view::npos && encoded[i + j] != '=') {
        throw nav2_core::PlannerException("Invalid UPath factor encoding character");
      }
      block = (block << 6) | static_cast<std::uint32_t>(
        encoded[i + j] == '=' ? 0 : index);
    }
    decoded.push_back(static_cast<std::uint8_t>(block >> 16));
    if (!pad2) decoded.push_back(static_cast<std::uint8_t>(block >> 8));
    if (!pad3) decoded.push_back(static_cast<std::uint8_t>(block));
  }
  return decoded;
}

class UPathPlanner : public nav2_core::GlobalPlanner {
  rclcpp_lifecycle::LifecycleNode::SharedPtr node_;
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_;
  std::shared_ptr<tf2_ros::Buffer> tf_;
  rclcpp_lifecycle::LifecyclePublisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diagnostics_;
  std::string name_, python_, worker_, buffer_;
  Json config_, ready_;
  std::mutex mutex_;
  std::atomic<bool> active_{false};
  pid_t pid_{-1};
  int fd_{-1};
  double planning_timeout_{60.0};
  bool stage_timing_{true};
  double last_diagnostics_publish_time_ms_{0.0};
  double last_metrics_log_time_ms_{0.0};

  using Clock = std::chrono::steady_clock;
  static double milliseconds(const Clock::time_point & begin, const Clock::time_point & end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
  }

  template<class T> T parameter(const std::string & key, T value) {
    auto full = name_ + "." + key;
    if (!node_->has_parameter(full)) node_->declare_parameter(full, value);
    return node_->get_parameter(full).get_value<T>();
  }
  void stop() noexcept {
    if (fd_ >= 0) {close(fd_); fd_ = -1;}
    if (pid_ > 0) {
      // The dedicated process group also contains the model subprocess.
      kill(-pid_, SIGKILL);
      while (waitpid(pid_, nullptr, 0) < 0 && errno == EINTR) {}
      pid_ = -1;
    }
    buffer_.clear();
  }
  Json exchange(const Json & request, double timeout, const std::function<bool()> & cancel,
      Json * timings = nullptr, const std::vector<std::uint8_t> * payload = nullptr,
      std::vector<std::uint8_t> * response_payload = nullptr) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout);
    auto serialize_begin = Clock::now();
    std::string outgoing = request.dump() + "\n";
    if (payload) {
      outgoing.append(
        reinterpret_cast<const char *>(payload->data()), payload->size());
    }
    auto exchange_begin = Clock::now();
    if (timings) (*timings)["request_serialize_time_ms"] = milliseconds(serialize_begin, exchange_begin);
    size_t sent = 0;
    std::optional<Json> response_header;
    size_t response_header_bytes = 0;
    size_t response_bytes = 0;
    try {
      for (;;) {
        if (cancel && cancel()) throw nav2_core::PlannerCancelled("UPath computation canceled");
        if (std::chrono::steady_clock::now() >= deadline) throw nav2_core::PlannerTimedOut("UPath worker timeout");
        if (sent == outgoing.size()) {
          if (!response_header) {
            const auto newline = buffer_.find('\n');
            if (newline != std::string::npos) {
              const auto parse_begin = Clock::now();
              response_header = Json::parse(buffer_.substr(0, newline));
              const auto parse_end = Clock::now();
              if (timings) {
                (*timings)["response_parse_time_ms"] = milliseconds(parse_begin, parse_end);
              }
              response_header_bytes = newline + 1;
              response_bytes = response_header->value("factor_bytes", static_cast<size_t>(0));
              if (response_bytes > 128 * 128 * sizeof(float) ||
                (response_bytes != 0 && !response_payload))
              {
                throw nav2_core::PlannerException("Invalid UPath binary response length");
              }
            }
          }
          if (response_header && buffer_.size() >= response_header_bytes + response_bytes) {
            const auto exchange_end = Clock::now();
            if (response_payload) {
              response_payload->assign(
                buffer_.begin() + static_cast<std::ptrdiff_t>(response_header_bytes),
                buffer_.begin() + static_cast<std::ptrdiff_t>(response_header_bytes + response_bytes));
            }
            buffer_.erase(0, response_header_bytes + response_bytes);
            if (timings) {
              (*timings)["worker_exchange_time_ms"] =
                milliseconds(exchange_begin, exchange_end);
            }
            if (response_header->contains("error")) {
              throw nav2_core::PlannerException(
                (*response_header)["error"].get<std::string>());
            }
            return *response_header;
          }
        }
        pollfd descriptor{fd_, static_cast<short>(sent < outgoing.size() ? POLLOUT : POLLIN), 0};
        int count = poll(&descriptor, 1, 10);
        if (count < 0 && errno == EINTR) continue;
        if (count < 0) throw nav2_core::PlannerException("UPath socket poll failed");
        if (!count) continue;
        if (descriptor.revents & POLLOUT) {
          auto n = send(fd_, outgoing.data() + sent, outgoing.size() - sent, MSG_NOSIGNAL | MSG_DONTWAIT);
          if (n > 0) sent += n;
          else if (errno != EAGAIN && errno != EINTR) throw nav2_core::PlannerException("UPath socket send failed");
        }
        if (descriptor.revents & POLLIN) {
          char bytes[65536];
          auto n = recv(fd_, bytes, sizeof(bytes), MSG_DONTWAIT);
          if (n > 0) buffer_.append(bytes, n);
          else if (n == 0 || (errno != EAGAIN && errno != EINTR)) throw nav2_core::PlannerException("UPath worker disconnected");
        } else if (descriptor.revents & (POLLERR | POLLHUP | POLLNVAL)) {
          throw nav2_core::PlannerException("UPath worker exited");
        }
      }
    } catch (...) {stop(); throw;}
  }
  void start(const std::function<bool()> & cancel = {}) {
    int sockets[2];
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sockets)) throw nav2_core::PlannerException("socketpair failed");
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addclose(&actions, sockets[0]);
    posix_spawn_file_actions_adddup2(&actions, sockets[1], 3);
    if (sockets[1] != 3) posix_spawn_file_actions_addclose(&actions, sockets[1]);
    posix_spawnattr_t attributes;
    posix_spawnattr_init(&attributes);
    posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP);
    posix_spawnattr_setpgroup(&attributes, 0);
    char argfd[] = "3";
    char * argv[] = {python_.data(), worker_.data(), argfd, nullptr};
    int error = posix_spawn(&pid_, python_.c_str(), &actions, &attributes, argv, environ);
    posix_spawn_file_actions_destroy(&actions);
    posix_spawnattr_destroy(&attributes);
    close(sockets[1]);
    if (error) {close(sockets[0]); pid_ = -1; throw nav2_core::PlannerException("Cannot spawn Python worker: " + std::to_string(error));}
    fd_ = sockets[0];
    ready_ = exchange(config_, config_["model_load_timeout"].get<double>() + 10., cancel);
    RCLCPP_INFO(node_->get_logger(), "%s worker ready: %s", name_.c_str(), ready_.dump().c_str());
  }
  void report(const std::string & state, const Json & values = Json::object()) {
    if (!diagnostics_ || !diagnostics_->is_activated()) return;
    auto prepare_begin = Clock::now();
    diagnostic_msgs::msg::DiagnosticArray message;
    message.header.stamp = node_->now();
    diagnostic_msgs::msg::DiagnosticStatus status;
    status.name = name_; status.hardware_id = config_["device"].get<std::string>();
    status.message = state;
    status.level = state == "error" ? 2 : (state == "octile_fallback" ? 1 : 0);
    auto metrics = values;
    metrics["worker_pid"] = pid_;
    metrics["model_pid"] = ready_.is_object() ? ready_.value("model_pid", -1) : -1;
    for (auto it = metrics.begin(); it != metrics.end(); ++it) {
      diagnostic_msgs::msg::KeyValue value;
      value.key = it.key(); value.value = it.value().dump(); status.values.push_back(value);
    }
    if (metrics.contains("measured_stage_sum_ms")) {
      const double prepare_ms = milliseconds(prepare_begin, Clock::now());
      diagnostic_msgs::msg::KeyValue prepare_value;
      prepare_value.key = "diagnostics_prepare_time_ms";
      prepare_value.value = Json(prepare_ms).dump();
      status.values.push_back(prepare_value);
      diagnostic_msgs::msg::KeyValue accounted_value;
      accounted_value.key = "server_accounted_stage_sum_ms";
      accounted_value.value = Json(metrics.value("measured_stage_sum_ms", 0.) + prepare_ms +
        last_diagnostics_publish_time_ms_ + last_metrics_log_time_ms_).dump();
      status.values.push_back(accounted_value);
      diagnostic_msgs::msg::KeyValue publish_value;
      publish_value.key = "previous_diagnostics_publish_time_ms";
      publish_value.value = Json(last_diagnostics_publish_time_ms_).dump();
      status.values.push_back(publish_value);
      diagnostic_msgs::msg::KeyValue log_value;
      log_value.key = "previous_metrics_log_time_ms";
      log_value.value = Json(last_metrics_log_time_ms_).dump();
      status.values.push_back(log_value);
    }
    message.status.push_back(status);
    auto publish_begin = Clock::now();
    diagnostics_->publish(message);
    if (metrics.contains("measured_stage_sum_ms")) {
      last_diagnostics_publish_time_ms_ = milliseconds(publish_begin, Clock::now());
    }
  }
  geometry_msgs::msg::PoseStamped transform(const geometry_msgs::msg::PoseStamped & input, const std::string & frame) {
    if (input.header.frame_id.empty()) throw nav2_core::PlannerTFError("Empty pose frame");
    auto result = input;
    try {if (input.header.frame_id != frame) result = tf_->transform(input, frame, tf2::durationFromSec(0.2));}
    catch (const tf2::TransformException & e) {throw nav2_core::PlannerTFError(e.what());}
    auto & p = result.pose.position;
    auto & q = result.pose.orientation;
    double norm = std::sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w);
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) || !std::isfinite(norm) || norm < 1e-12)
      throw nav2_core::PlannerException("Invalid position or quaternion");
    q.x /= norm; q.y /= norm; q.z /= norm; q.w /= norm;
    return result;
  }
public:
  ~UPathPlanner() override {stop();}
  void configure(const rclcpp_lifecycle::LifecycleNode::WeakPtr & parent, std::string name,
      std::shared_ptr<tf2_ros::Buffer> tf, std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap) override {
    std::lock_guard<std::mutex> lock(mutex_);
    stop(); node_ = parent.lock(); name_ = name; tf_ = tf; costmap_ = costmap;
    if (!node_ || !tf_ || !costmap_) throw nav2_core::PlannerException("Missing lifecycle dependencies");
    const char * experiment_env = std::getenv("EXPERIMENT_DIR");
    const char * upath_env = std::getenv("UPATH_ROOT");
    const char * python_env = std::getenv("UPATH_PYTHON");
    const std::string module_default = experiment_env ? experiment_env : "";
    const std::string upath_default = upath_env ? upath_env :
      (module_default.empty() ? "" :
        (std::filesystem::path(module_default).parent_path() / "UPath").string());
    const std::string python_default = python_env ? python_env :
      (module_default.empty() ? "python3" : module_default + "/.venv/bin/python");
    python_ = parameter<std::string>("python_executable", python_default);
    worker_ = parameter<std::string>("worker_path", ament_index_cpp::get_package_prefix("upath_nav2_planner") + "/lib/upath_nav2_planner/worker.py");
    config_ = {{"model_path", parameter<std::string>("model_path", "")},
      {"device", parameter<std::string>("device", "cpu")},
      {"heuristic_mode", parameter<std::string>("heuristic_mode", "upath")},
      {"input_size", parameter<int>("input_size", 64)},
      {"module_root", parameter<std::string>("module_root", module_default)},
      {"upath_root", parameter<std::string>("upath_root", upath_default)},
      {"allow_unknown", parameter<bool>("allow_unknown", false)},
      {"collision_threshold", parameter<int>("collision_threshold", 253)},
      {"inflation_cost_penalty", parameter<double>("inflation_cost_penalty", 2.)},
      {"unknown_cost_penalty", parameter<double>("unknown_cost_penalty", 3.)},
      {"max_heuristic_multiplier", parameter<double>("max_heuristic_multiplier", 4.)},
      {"inference_timeout", parameter<double>("inference_timeout", 2.)},
      {"model_load_timeout", parameter<double>("model_load_timeout", 60.)},
      {"enable_fallback", parameter<bool>("enable_fallback", true)},
      {"search_backend", parameter<std::string>("search_backend", "python")},
      {"use_cuda_graph", parameter<bool>("use_cuda_graph", true)},
      {"cpu_execution_mode", parameter<std::string>("cpu_execution_mode", "eager")},
      {"factor_cache_size", parameter<int>("factor_cache_size", 0)},
      {"cpu_warmup_steps", parameter<int>("cpu_warmup_steps", 0)},
      {"output_validation", parameter<std::string>("output_validation", "")},
      {"stage_timing", parameter<bool>("stage_timing", true)}};
    stage_timing_ = config_["stage_timing"].get<bool>();
    planning_timeout_ = parameter<double>("planning_timeout", 60.);
    for (double value : {planning_timeout_, config_["inference_timeout"].get<double>(), config_["model_load_timeout"].get<double>()})
      if (!std::isfinite(value) || value <= 0) throw nav2_core::PlannerException("Timeouts must be finite and positive");
    auto heuristic_mode = config_["heuristic_mode"].get<std::string>();
    if (heuristic_mode != "upath" && heuristic_mode != "octile")
      throw nav2_core::PlannerException("heuristic_mode must be 'upath' or 'octile'");
    if (heuristic_mode == "upath" && (config_["module_root"].get<std::string>().empty() ||
        config_["upath_root"].get<std::string>().empty()))
      throw nav2_core::PlannerException("Set EXPERIMENT_DIR and UPATH_ROOT or configure module_root and upath_root");
    const auto search_backend = config_["search_backend"].get<std::string>();
    if (search_backend != "python" && search_backend != "cpp")
      throw nav2_core::PlannerException("search_backend must be 'python' or 'cpp'");
    if (heuristic_mode == "upath" && search_backend == "cpp") {
      worker_ = parameter<std::string>("model_worker_path",
        ament_index_cpp::get_package_prefix("upath_nav2_planner") +
        "/lib/upath_nav2_planner/model_worker.py");
    }
    if (config_["input_size"] != 64 && config_["input_size"] != 128) throw nav2_core::PlannerException("input_size must be 64 or 128");
    if (parameter<bool>("publish_diagnostics", true)) diagnostics_ = node_->create_publisher<diagnostic_msgs::msg::DiagnosticArray>(name_ + "/diagnostics", 10);
    if (heuristic_mode == "upath") start();
  }
  void activate() override {std::lock_guard<std::mutex> lock(mutex_); active_ = true; if (diagnostics_) diagnostics_->on_activate();}
  void deactivate() override {active_ = false; std::lock_guard<std::mutex> lock(mutex_); if (diagnostics_) diagnostics_->on_deactivate();}
  void cleanup() override {active_ = false; std::lock_guard<std::mutex> lock(mutex_); stop(); diagnostics_.reset(); costmap_.reset(); tf_.reset(); node_.reset();}
  nav_msgs::msg::Path createPlan(const geometry_msgs::msg::PoseStamped & input_start,
      const geometry_msgs::msg::PoseStamped & input_goal, std::function<bool()> cancel_checker) override {
    std::lock_guard<std::mutex> lock(mutex_);
    auto plugin_begin = Clock::now();
    if (!active_) throw nav2_core::PlannerException("UPath planner is inactive");
    auto cancel = [&]() {return !active_ || (cancel_checker && cancel_checker());};
    try {
      if (cancel()) throw nav2_core::PlannerCancelled("Canceled before planning");
      auto frame = costmap_->getGlobalFrameID();
      auto start_pose = transform(input_start, frame), goal_pose = transform(input_goal, frame);
      auto map = costmap_->getCostmap();
      size_t width, height;
      double resolution, origin_x, origin_y;
      std::vector<std::uint8_t> data;
      auto snapshot_begin = Clock::now();
      {
        std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> map_lock(*map->getMutex());
        width = map->getSizeInCellsX(); height = map->getSizeInCellsY();
        if (!width || !height || width * height > 4000000) throw nav2_core::PlannerException("Costmap must have 1..4000000 cells");
        data.assign(map->getCharMap(), map->getCharMap() + width*height);
        resolution = map->getResolution(); origin_x = map->getOriginX(); origin_y = map->getOriginY();
      }
      auto snapshot_end = Clock::now();

      const bool cpp_upath = config_["heuristic_mode"].get<std::string>() == "upath" &&
        config_["search_backend"].get<std::string>() == "cpp";
      if (config_["heuristic_mode"].get<std::string>() == "octile" || cpp_upath) {
        report("planning");
        auto prepare_begin = Clock::now();
        core::Costmap core_map{width, height, resolution, origin_x, origin_y, std::move(data)};
        core::SearchOptions options;
        options.policy.allow_unknown = config_["allow_unknown"].get<bool>();
        options.policy.collision_threshold = config_["collision_threshold"].get<int>();
        options.policy.inflation_cost_penalty = config_["inflation_cost_penalty"].get<double>();
        options.policy.unknown_cost_penalty = config_["unknown_cost_penalty"].get<double>();
        options.max_heuristic_multiplier = config_["max_heuristic_multiplier"].get<double>();
        options.cancellation = cancel;
        const auto start_cell = core_map.worldToMap(
          start_pose.pose.position.x, start_pose.pose.position.y);
        const auto goal_cell = core_map.worldToMap(
          goal_pose.pose.position.x, goal_pose.pose.position.y);
        auto prepare_end = Clock::now();

        Json metrics = {
          {"planner_backend", "cpp"}, {"heuristic_mode", "octile"},
          {"inference_time_ms", 0.0}, {"inference_error", nullptr},
          {"heuristic_fallbacks", 0}, {"heuristic_clamps", 0}
        };
        if (stage_timing_) {
          metrics.update({
            {"snapshot_costmap_time_ms", milliseconds(snapshot_begin, snapshot_end)},
            {"core_prepare_time_ms", milliseconds(prepare_begin, prepare_end)},
            {"model_grid_prepare_time_ms", 0.0},
            {"request_prepare_time_ms", 0.0}, {"request_serialize_time_ms", 0.0},
            {"worker_exchange_time_ms", 0.0}, {"response_parse_time_ms", 0.0},
            {"json_cleanup_time_ms", 0.0}, {"worker_json_parse_time_ms", 0.0},
            {"worker_data_prep_time_ms", 0.0}, {"worker_core_search_time_ms", 0.0},
            {"worker_postprocess_time_ms", 0.0}, {"worker_processing_time_ms", 0.0},
            {"worker_exchange_residual_time_ms", 0.0}
          });
        }
        auto measured_cpp_stages = [&]() {
          return metrics.value("snapshot_costmap_time_ms", 0.) +
            metrics.value("core_prepare_time_ms", 0.) +
            metrics.value("model_grid_prepare_time_ms", 0.) +
            metrics.value("request_prepare_time_ms", 0.) +
            metrics.value("request_serialize_time_ms", 0.) +
            metrics.value("worker_exchange_time_ms", 0.) +
            metrics.value("response_parse_time_ms", 0.) +
            metrics.value("factor_map_parse_time_ms", 0.) +
            metrics.value("core_search_call_time_ms", 0.) +
            metrics.value("core_path_validation_time_ms", 0.) +
            metrics.value("ros_path_creation_time_ms", 0.);
        };
        if (!start_cell || !goal_cell) {
          metrics["expansions"] = 0;
          metrics["search_time_ms"] = 0.0;
          metrics["path_cost"] = nullptr;
          if (stage_timing_) {
            metrics["core_search_call_time_ms"] = 0.0;
            metrics["core_path_validation_time_ms"] = 0.0;
            metrics["ros_path_creation_time_ms"] = 0.0;
            const auto plugin_end = Clock::now();
            metrics["plugin_total_time_ms"] = milliseconds(plugin_begin, plugin_end);
            const double measured = metrics.value("snapshot_costmap_time_ms", 0.) +
              metrics.value("core_prepare_time_ms", 0.);
            metrics["measured_stage_sum_ms"] = measured;
            metrics["plugin_unmeasured_time_ms"] =
              std::max(0.0, metrics.value("plugin_total_time_ms", 0.) - measured);
          }
          report(cpp_upath ? "upath" : "octile", metrics);
          if (!start_cell) throw nav2_core::StartOutsideMapBounds("start_outside");
          throw nav2_core::GoalOutsideMapBounds("goal_outside");
        }

        if (cpp_upath && *start_cell != *goal_cell) {
          const auto model_grid_begin = Clock::now();
          const auto model_grid = core::AStarCore::prepareModelGrid(
            core_map, *start_cell, *goal_cell,
            static_cast<std::size_t>(config_["input_size"].get<int>()), options.policy);
          const auto model_grid_end = Clock::now();
          if (model_grid.start_in_collision) {
            throw nav2_core::StartOccupied("start_in_collision");
          }
          if (model_grid.goal_in_collision) {
            throw nav2_core::GoalOccupied("goal_in_collision");
          }
          const auto & transform = model_grid.transform;
          const auto request_begin = Clock::now();
          Json request = {
            {"inference_only", true},
            {"output_validation", parameter<std::string>("output_validation", "")},
            {"model_grid_encoding", "raw-u8"},
            {"model_grid_bytes", model_grid.obstacle_grid.size()},
            {"model_size", transform.model_size},
            {"model_goal", {model_grid.goal_model.y, model_grid.goal_model.x}},
            {"transform", {
              {"source_width", transform.source_width},
              {"source_height", transform.source_height},
              {"model_size", transform.model_size},
              {"content_width", transform.content_width},
              {"content_height", transform.content_height},
              {"offset_x", transform.offset_x}, {"offset_y", transform.offset_y}}}
          };
          const auto request_end = Clock::now();
          if (stage_timing_) {
            metrics["model_grid_prepare_time_ms"] =
              milliseconds(model_grid_begin, model_grid_end);
            metrics["request_prepare_time_ms"] = milliseconds(request_begin, request_end);
          }
          if (pid_ < 0) start(cancel);
          Json exchange_timings = Json::object();
          std::vector<std::uint8_t> factor_payload;
          std::optional<Json> response;
          const auto exchange_start = Clock::now();
          const double inference_timeout = config_["inference_timeout"].get<double>();
          try {
            response = exchange(
              request, std::min(planning_timeout_, inference_timeout), cancel,
              stage_timing_ ? &exchange_timings : nullptr,
              &model_grid.obstacle_grid, &factor_payload);
          } catch (const nav2_core::PlannerTimedOut &) {
            if (!config_["enable_fallback"].get<bool>()) throw;
            metrics["heuristic_mode"] = "octile_fallback";
            metrics["inference_error"] = "TimeoutError: inference timeout; model stopped until reconfigure";
            metrics["inference_time_ms"] = milliseconds(exchange_start, Clock::now());
            if (stage_timing_) {
              exchange_timings["worker_exchange_time_ms"] =
                milliseconds(exchange_start, Clock::now());
            }
          }
          if (stage_timing_) metrics.update(exchange_timings);
          if (response) {
          if (!response->value("inference_only", false)) {
            const auto reason = response->value("reason", "invalid_worker_response");
            if (reason == "start_in_collision") throw nav2_core::StartOccupied(reason);
            if (reason == "goal_in_collision") throw nav2_core::GoalOccupied(reason);
            throw nav2_core::PlannerException(reason);
          }
          metrics.update(response->at("metrics"));
          const auto factor_parse_begin = Clock::now();
          const bool has_factors = response->value("factor_bytes", static_cast<size_t>(0)) != 0;
          if (has_factors) {
            const auto & transform = response->at("transform");
            const int source_width = transform.at("source_width").get<int>();
            const int source_height = transform.at("source_height").get<int>();
            const int model_size = transform.at("model_size").get<int>();
            const int content_width = transform.at("content_width").get<int>();
            const int content_height = transform.at("content_height").get<int>();
            const int offset_x = transform.at("offset_x").get<int>();
            const int offset_y = transform.at("offset_y").get<int>();
            if (source_width != static_cast<int>(width) ||
              source_height != static_cast<int>(height) ||
              (model_size != 64 && model_size != 128) ||
              content_width < 1 || content_height < 1 ||
              offset_x < 0 || offset_y < 0 ||
              offset_x + content_width > model_size ||
              offset_y + content_height > model_size ||
              response->at("factor_encoding") != "raw-f32le" ||
              factor_payload.size() != static_cast<size_t>(model_size * model_size * 4))
            {
              throw nav2_core::PlannerException("Invalid direct-model factor map");
            }
            std::vector<std::optional<double>> factors;
            factors.reserve(static_cast<size_t>(model_size * model_size));
            for (size_t i = 0; i < factor_payload.size(); i += 4) {
              std::uint32_t bits = 0;
              for (size_t byte = 0; byte < 4; ++byte) {
                bits |= static_cast<std::uint32_t>(factor_payload[i + byte]) << (byte * 8);
              }
              float factor;
              std::memcpy(&factor, &bits, sizeof(factor));
              factors.push_back(std::isfinite(factor) ?
                std::optional<double>(static_cast<double>(factor)) : std::nullopt);
            }
            options.correction_factor = [factors = std::move(factors), source_width,
                source_height, model_size, content_width, content_height, offset_x, offset_y]
                (core::Cell cell) -> std::optional<double> {
              const int model_x = offset_x + std::min(content_width - 1,
                static_cast<int>((cell.x + 0.5) * content_width / source_width));
              const int model_y = offset_y + std::min(content_height - 1,
                static_cast<int>((cell.y + 0.5) * content_height / source_height));
              return factors[static_cast<size_t>(model_y * model_size + model_x)];
            };
          }
          if (stage_timing_) {
            metrics["factor_map_parse_time_ms"] =
              milliseconds(factor_parse_begin, Clock::now());
            metrics["worker_exchange_residual_time_ms"] = std::max(0.0,
              metrics.value("worker_exchange_time_ms", 0.) -
              metrics.value("worker_processing_time_ms", 0.));
          }
          }
        }

        auto search_begin = Clock::now();
        const auto search_deadline = search_begin +
          std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(planning_timeout_));
        bool search_timed_out = false;
        options.cancellation = [&]() {
          search_timed_out = Clock::now() >= search_deadline;
          return search_timed_out || cancel();
        };
        const core::AStarCore astar;
        auto result = astar.search(core_map, *start_cell, *goal_cell, options);
        auto search_end = Clock::now();
        metrics["expansions"] = result.metrics.expansions;
        metrics["search_time_ms"] = result.metrics.search_time_ms;
        if (stage_timing_) {
          metrics["core_search_call_time_ms"] = milliseconds(search_begin, search_end);
        }
        metrics["path_cost"] = result.metrics.path_cost ? Json(*result.metrics.path_cost) : Json(nullptr);
        if (!cpp_upath || !metrics.contains("heuristic_mode")) {
          metrics["heuristic_mode"] = result.metrics.heuristic_mode;
        }
        metrics["heuristic_fallbacks"] = result.metrics.heuristic_fallbacks;
        metrics["heuristic_clamps"] = result.metrics.heuristic_clamps;
        if (result.canceled) {
          if (search_timed_out) throw nav2_core::PlannerTimedOut("UPath search timeout");
          throw nav2_core::PlannerCancelled("UPath computation canceled");
        }

        auto validation_begin = Clock::now();
        const bool path_valid = !result.found ||
          core::AStarCore::validatePath(core_map, result.path, options.policy);
        auto validation_end = Clock::now();
        if (stage_timing_) {
          metrics["core_path_validation_time_ms"] =
            milliseconds(validation_begin, validation_end);
        }
        if (!path_valid) {
          throw nav2_core::PlannerException("C++ planner core returned an invalid path");
        }
        if (!result.found) {
          if (stage_timing_) {
            metrics["ros_path_creation_time_ms"] = 0.0;
            const auto plugin_end = Clock::now();
            metrics["plugin_total_time_ms"] = milliseconds(plugin_begin, plugin_end);
            const double measured = measured_cpp_stages();
            metrics["measured_stage_sum_ms"] = measured;
            metrics["plugin_unmeasured_time_ms"] =
              std::max(0.0, metrics.value("plugin_total_time_ms", 0.) - measured);
          }
          report(metrics.value("heuristic_mode", "octile"), metrics);
          if (result.reason == "start_in_collision") throw nav2_core::StartOccupied(result.reason);
          if (result.reason == "goal_in_collision") throw nav2_core::GoalOccupied(result.reason);
          throw nav2_core::NoValidPathCouldBeFound(result.reason);
        }

        auto path_begin = Clock::now();
        nav_msgs::msg::Path path;
        path.header.frame_id = frame;
        path.header.stamp = node_->now();
        start_pose.header = path.header;
        start_pose.pose.position.z = 0.;
        goal_pose.header = path.header;
        goal_pose.pose.position.z = 0.;
        path.poses.push_back(start_pose);
        for (const auto & cell : result.path) {
          const auto point = core_map.mapToWorld(cell);
          geometry_msgs::msg::PoseStamped pose;
          pose.header = path.header;
          pose.pose.position.x = point[0];
          pose.pose.position.y = point[1];
          pose.pose.orientation.w = 1.;
          path.poses.push_back(pose);
        }
        path.poses.push_back(goal_pose);
        for (size_t i = 0; i + 1 < path.poses.size(); ++i) {
          auto & pose = path.poses[i].pose;
          const auto & next = path.poses[i + 1].pose;
          const double dx = next.position.x - pose.position.x;
          const double dy = next.position.y - pose.position.y;
          const double yaw = (dx == 0 && dy == 0) ? 0 : std::atan2(dy, dx);
          pose.orientation.x = 0;
          pose.orientation.y = 0;
          pose.orientation.z = std::sin(yaw / 2);
          pose.orientation.w = std::cos(yaw / 2);
        }
        auto path_end = Clock::now();
        if (stage_timing_) {
          metrics["ros_path_creation_time_ms"] = milliseconds(path_begin, path_end);
          const auto plugin_end = Clock::now();
          metrics["plugin_total_time_ms"] = milliseconds(plugin_begin, plugin_end);
          const double measured = measured_cpp_stages();
          metrics["measured_stage_sum_ms"] = measured;
          metrics["plugin_unmeasured_time_ms"] =
            std::max(0.0, metrics.value("plugin_total_time_ms", 0.) - measured);
        }
        report(metrics.value("heuristic_mode", "octile"), metrics);
        auto log_begin = Clock::now();
        RCLCPP_INFO(node_->get_logger(),
          "%s backend=cpp search_time_ms=%.3f plugin_total_time_ms=%.3f expansions=%zu mode=%s",
          name_.c_str(), result.metrics.search_time_ms,
          metrics.value("plugin_total_time_ms", 0.), result.metrics.expansions,
          metrics.value("heuristic_mode", "none").c_str());
        last_metrics_log_time_ms_ = milliseconds(log_begin, Clock::now());
        if (cancel()) throw nav2_core::PlannerCancelled("Canceled after search");
        return path;
      }

      Json request;
      auto request_begin = snapshot_end;
      request = {{"width", width}, {"height", height}, {"resolution", resolution},
        {"origin_x", origin_x}, {"origin_y", origin_y}, {"data", std::move(data)}};
      request["start"] = {start_pose.pose.position.x, start_pose.pose.position.y};
      request["goal"] = {goal_pose.pose.position.x, goal_pose.pose.position.y};
      auto request_end = Clock::now();
      if (pid_ < 0) start(cancel);
      report("planning");
      Json wrapper_timings = Json::object();
      if (stage_timing_) {
        wrapper_timings = {{"snapshot_costmap_time_ms", milliseconds(snapshot_begin, snapshot_end)},
          {"request_prepare_time_ms", milliseconds(request_begin, request_end)}};
      }
      auto result = exchange(request, planning_timeout_, cancel, stage_timing_ ? &wrapper_timings : nullptr);
      auto metrics = result.value("metrics", Json::object());
      if (stage_timing_) metrics.update(wrapper_timings);
      if (!result.value("found", false)) {
        auto reason = result.value("reason", "no_path");
        if (stage_timing_) {
          metrics["ros_path_creation_time_ms"] = 0.0;
          auto cleanup_begin = Clock::now();
          request.clear(); result.clear();
          auto cleanup_end = Clock::now();
          metrics["json_cleanup_time_ms"] = milliseconds(cleanup_begin, cleanup_end);
          auto plugin_end = Clock::now();
          metrics["plugin_total_time_ms"] = milliseconds(plugin_begin, plugin_end);
          const double measured = metrics.value("snapshot_costmap_time_ms", 0.) +
            metrics.value("request_prepare_time_ms", 0.) + metrics.value("request_serialize_time_ms", 0.) +
            metrics.value("worker_exchange_time_ms", 0.) + metrics.value("response_parse_time_ms", 0.) +
            metrics.value("json_cleanup_time_ms", 0.);
          metrics["measured_stage_sum_ms"] = measured;
          metrics["plugin_unmeasured_time_ms"] = std::max(0.0, metrics.value("plugin_total_time_ms", 0.) - measured);
        }
        report(metrics.value("heuristic_mode", "error"), metrics);
        if (reason == "start_outside") throw nav2_core::StartOutsideMapBounds(reason);
        if (reason == "goal_outside") throw nav2_core::GoalOutsideMapBounds(reason);
        if (reason == "start_in_collision") throw nav2_core::StartOccupied(reason);
        if (reason == "goal_in_collision") throw nav2_core::GoalOccupied(reason);
        throw nav2_core::NoValidPathCouldBeFound(reason);
      }
      auto path_begin = Clock::now();
      nav_msgs::msg::Path path;
      path.header.frame_id = frame; path.header.stamp = node_->now();
      // Retain cell centers: connecting exact endpoints via their own centers avoids
      // diagonal shortcuts across cell corners when poses are near cell boundaries.
      start_pose.header = path.header; start_pose.pose.position.z = 0.;
      goal_pose.header = path.header; goal_pose.pose.position.z = 0.;
      path.poses.push_back(start_pose);
      for (const auto & point : result.at("path")) {
        geometry_msgs::msg::PoseStamped pose;
        pose.header = path.header; pose.pose.position.x = point[0]; pose.pose.position.y = point[1];
        pose.pose.orientation.w = 1.; path.poses.push_back(pose);
      }
      path.poses.push_back(goal_pose);
      for (size_t i = 0; i + 1 < path.poses.size(); ++i) {
        auto & pose = path.poses[i].pose; const auto & next = path.poses[i+1].pose;
        double dx = next.position.x - pose.position.x, dy = next.position.y - pose.position.y;
        double yaw = (dx == 0 && dy == 0) ? 0 : std::atan2(dy, dx);
        pose.orientation.x = 0; pose.orientation.y = 0; pose.orientation.z = std::sin(yaw/2); pose.orientation.w = std::cos(yaw/2);
      }
      auto path_end = Clock::now();
      if (stage_timing_) {
        metrics["ros_path_creation_time_ms"] = milliseconds(path_begin, path_end);
        auto cleanup_begin = Clock::now();
        request.clear(); result.clear();
        auto cleanup_end = Clock::now();
        metrics["json_cleanup_time_ms"] = milliseconds(cleanup_begin, cleanup_end);
        auto plugin_end = Clock::now();
        metrics["plugin_total_time_ms"] = milliseconds(plugin_begin, plugin_end);
        const double measured = metrics.value("snapshot_costmap_time_ms", 0.) +
          metrics.value("request_prepare_time_ms", 0.) + metrics.value("request_serialize_time_ms", 0.) +
          metrics.value("worker_exchange_time_ms", 0.) + metrics.value("response_parse_time_ms", 0.) +
          metrics.value("ros_path_creation_time_ms", 0.) + metrics.value("json_cleanup_time_ms", 0.);
        metrics["measured_stage_sum_ms"] = measured;
        metrics["plugin_unmeasured_time_ms"] = std::max(0.0, metrics.value("plugin_total_time_ms", 0.) - measured);
        const double worker_timed = metrics.value("worker_processing_time_ms", 0.);
        metrics["worker_exchange_residual_time_ms"] =
          std::max(0.0, metrics.value("worker_exchange_time_ms", 0.) - worker_timed);
      }
      report(metrics.value("heuristic_mode", "error"), metrics);
      auto log_begin = Clock::now();
      RCLCPP_INFO(node_->get_logger(),
        "%s inference_time_ms=%.3f search_time_ms=%.3f plugin_total_time_ms=%.3f expansions=%d mode=%s",
        name_.c_str(), metrics.value("inference_time_ms", 0.), metrics.value("search_time_ms", 0.),
        metrics.value("plugin_total_time_ms", 0.), metrics.value("expansions", 0),
        metrics.value("heuristic_mode", "none").c_str());
      last_metrics_log_time_ms_ = milliseconds(log_begin, Clock::now());
      if (cancel()) {stop(); throw nav2_core::PlannerCancelled("Canceled after search");}
      return path;
    } catch (const nav2_core::PlannerCancelled &) {stop(); report("canceled"); throw;}
      catch (const std::exception & e) {report("error", {{"error", e.what()}}); throw;}
  }
};
}
PLUGINLIB_EXPORT_CLASS(upath_nav2_planner::UPathPlanner, nav2_core::GlobalPlanner)
