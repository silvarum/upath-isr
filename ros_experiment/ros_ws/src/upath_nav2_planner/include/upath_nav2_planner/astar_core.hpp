#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace upath_nav2_planner::core {

constexpr std::uint8_t kInscribedInflatedObstacle = 253;
constexpr std::uint8_t kLethalObstacle = 254;
constexpr std::uint8_t kNoInformation = 255;

struct Cell {
  int x{};
  int y{};
  bool operator==(const Cell & other) const noexcept {return x == other.x && y == other.y;}
  bool operator!=(const Cell & other) const noexcept {return !(*this == other);}
};

struct Costmap {
  std::size_t width{};
  std::size_t height{};
  double resolution{};
  double origin_x{};
  double origin_y{};
  std::vector<std::uint8_t> data;

  void validate() const;
  bool inBounds(Cell cell) const noexcept;
  std::size_t index(Cell cell) const;
  Cell cell(std::size_t index) const;
  std::array<double, 2> mapToWorld(Cell cell) const;
  std::optional<Cell> worldToMap(double world_x, double world_y) const;
};

struct CostmapPolicy {
  bool allow_unknown{false};
  int collision_threshold{kInscribedInflatedObstacle};
  double inflation_cost_penalty{2.0};
  double unknown_cost_penalty{3.0};
  double additional_footprint_radius_m{0.0};

  void validate() const;
};

struct SearchMetrics {
  std::size_t expansions{};
  std::optional<double> path_cost;
  double search_time_ms{};
  std::string heuristic_mode{"octile"};
  std::size_t heuristic_fallbacks{};
  std::size_t heuristic_clamps{};
};

struct SearchResult {
  bool found{};
  std::vector<Cell> path;
  SearchMetrics metrics;
  std::string reason;
  bool canceled{};
};

// Future UPath integration may provide a full-resolution lookup backed by a
// model-grid transform. nullopt or a non-finite value falls back to octile for
// that cell. No model runtime is linked into this standalone core.
using CorrectionFactorLookup = std::function<std::optional<double>(Cell)>;
using CancellationCallback = std::function<bool()>;

struct SearchOptions {
  CostmapPolicy policy;
  double max_heuristic_multiplier{4.0};
  CorrectionFactorLookup correction_factor;
  CancellationCallback cancellation;
};

struct ModelGridTransform {
  std::size_t source_width{};
  std::size_t source_height{};
  std::size_t model_size{};
  std::size_t content_width{};
  std::size_t content_height{};
  std::size_t offset_x{};
  std::size_t offset_y{};
};

struct ModelGrid {
  ModelGridTransform transform;
  std::vector<std::uint8_t> obstacle_grid;
  Cell start_model;
  Cell goal_model;
  bool start_in_collision{};
  bool goal_in_collision{};
};

class AStarCore {
public:
  SearchResult search(
    const Costmap & costmap, Cell start, Cell goal,
    const SearchOptions & options = SearchOptions{}) const;

  static double octileDistance(Cell cell, Cell goal, double resolution);
  static bool validatePath(
    const Costmap & costmap, const std::vector<Cell> & path,
    const CostmapPolicy & policy = CostmapPolicy{});
  static std::optional<double> calculatePathCost(
    const Costmap & costmap, const std::vector<Cell> & path,
    const CostmapPolicy & policy = CostmapPolicy{});
  static ModelGrid prepareModelGrid(
    const Costmap & costmap, Cell start, Cell goal, std::size_t model_size,
    const CostmapPolicy & policy = CostmapPolicy{});
};

}  // namespace upath_nav2_planner::core
