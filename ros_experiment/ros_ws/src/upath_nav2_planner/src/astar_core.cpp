#include "upath_nav2_planner/astar_core.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>
#include <utility>

namespace upath_nav2_planner::core {
namespace {

constexpr double kOrthogonalCost = 1.0;

struct Move {
  int dx;
  int dy;
  double geometric_cost;
};

const std::array<Move, 8> kMoves{{
  {-1, 0, kOrthogonalCost},
  {1, 0, kOrthogonalCost},
  {0, -1, kOrthogonalCost},
  {0, 1, kOrthogonalCost},
  {-1, -1, std::sqrt(2.0)},
  {-1, 1, std::sqrt(2.0)},
  {1, -1, std::sqrt(2.0)},
  {1, 1, std::sqrt(2.0)},
}};

std::vector<std::uint8_t> collisionMask(
  const Costmap & costmap, const CostmapPolicy & policy)
{
  std::vector<std::uint8_t> occupied(costmap.data.size(), 0);
  for (std::size_t index = 0; index < costmap.data.size(); ++index) {
    const auto value = costmap.data[index];
    const bool unknown = value == kNoInformation;
    occupied[index] = static_cast<std::uint8_t>(
      (!unknown && value >= policy.collision_threshold) || (!policy.allow_unknown && unknown));
  }

  const int radius_cells = static_cast<int>(
    std::ceil(policy.additional_footprint_radius_m / costmap.resolution));
  if (radius_cells == 0) {
    return occupied;
  }
  auto dilated = occupied;
  for (int dy = -radius_cells; dy <= radius_cells; ++dy) {
    for (int dx = -radius_cells; dx <= radius_cells; ++dx) {
      if (std::hypot(static_cast<double>(dx), static_cast<double>(dy)) * costmap.resolution >
        policy.additional_footprint_radius_m)
      {
        continue;
      }
      for (int y = 0; y < static_cast<int>(costmap.height); ++y) {
        for (int x = 0; x < static_cast<int>(costmap.width); ++x) {
          if (!occupied[static_cast<std::size_t>(y) * costmap.width + static_cast<std::size_t>(x)]) {
            continue;
          }
          const Cell target{x + dx, y + dy};
          if (costmap.inBounds(target)) {
            dilated[costmap.index(target)] = 1;
          }
        }
      }
    }
  }
  return dilated;
}

std::array<double, 256> traversalMultipliers(const CostmapPolicy & policy)
{
  std::array<double, 256> result{};
  const double normalizer = static_cast<double>(kInscribedInflatedObstacle - 1);
  for (std::size_t value = 0; value < result.size(); ++value) {
    result[value] = value == kNoInformation ?
      1.0 + policy.unknown_cost_penalty :
      1.0 + policy.inflation_cost_penalty *
      (static_cast<double>(std::min<std::size_t>(value, kInscribedInflatedObstacle - 1)) /
      normalizer);
  }
  return result;
}

struct QueueEntry {
  double estimate;
  std::size_t insertion_order;
  double path_cost;
  std::size_t cell_index;
};

struct QueueLater {
  bool operator()(const QueueEntry & left, const QueueEntry & right) const noexcept
  {
    if (left.estimate != right.estimate) {
      return left.estimate > right.estimate;
    }
    if (left.insertion_order != right.insertion_order) {
      return left.insertion_order > right.insertion_order;
    }
    if (left.path_cost != right.path_cost) {
      return left.path_cost > right.path_cost;
    }
    return left.cell_index > right.cell_index;
  }
};

std::vector<Cell> reconstruct(
  const std::vector<std::ptrdiff_t> & parents, std::size_t start,
  std::size_t goal, std::size_t width)
{
  std::vector<Cell> reversed;
  auto current = goal;
  reversed.push_back(Cell{
    static_cast<int>(current % width), static_cast<int>(current / width)});
  while (current != start) {
    const auto parent = parents[current];
    if (parent < 0) {
      throw std::logic_error("broken A* parent chain");
    }
    current = static_cast<std::size_t>(parent);
    reversed.push_back(Cell{
      static_cast<int>(current % width), static_cast<int>(current / width)});
  }
  std::reverse(reversed.begin(), reversed.end());
  return reversed;
}

}  // namespace

void Costmap::validate() const
{
  if (width == 0 || height == 0 || width > std::numeric_limits<std::size_t>::max() / height ||
    data.size() != width * height)
  {
    throw std::invalid_argument("costmap dimensions do not match data");
  }
  if (!std::isfinite(resolution) || resolution <= 0.0) {
    throw std::invalid_argument("costmap resolution must be finite and positive");
  }
  if (!std::isfinite(origin_x) || !std::isfinite(origin_y)) {
    throw std::invalid_argument("costmap origin must be finite");
  }
}

bool Costmap::inBounds(Cell cell) const noexcept
{
  return cell.x >= 0 && cell.y >= 0 &&
         static_cast<std::size_t>(cell.x) < width &&
         static_cast<std::size_t>(cell.y) < height;
}

std::size_t Costmap::index(Cell cell) const
{
  if (!inBounds(cell)) {
    throw std::out_of_range("costmap cell is outside map");
  }
  return static_cast<std::size_t>(cell.y) * width + static_cast<std::size_t>(cell.x);
}

Cell Costmap::cell(std::size_t cell_index) const
{
  if (cell_index >= data.size()) {
    throw std::out_of_range("costmap index is outside map");
  }
  return Cell{
    static_cast<int>(cell_index % width), static_cast<int>(cell_index / width)};
}

std::array<double, 2> Costmap::mapToWorld(Cell map_cell) const
{
  index(map_cell);
  return {
    origin_x + (static_cast<double>(map_cell.x) + 0.5) * resolution,
    origin_y + (static_cast<double>(map_cell.y) + 0.5) * resolution};
}

std::optional<Cell> Costmap::worldToMap(double world_x, double world_y) const
{
  if (!std::isfinite(world_x) || !std::isfinite(world_y)) {
    throw std::invalid_argument("world coordinates must be finite");
  }
  const double upper_x = origin_x + static_cast<double>(width) * resolution;
  const double upper_y = origin_y + static_cast<double>(height) * resolution;
  if (!(origin_x <= world_x && world_x < upper_x && origin_y <= world_y && world_y < upper_y)) {
    return std::nullopt;
  }
  Cell result{
    static_cast<int>(std::floor((world_x - origin_x) / resolution)),
    static_cast<int>(std::floor((world_y - origin_y) / resolution))};
  return inBounds(result) ? std::optional<Cell>(result) : std::nullopt;
}

ModelGrid AStarCore::prepareModelGrid(
  const Costmap & costmap, Cell start, Cell goal, std::size_t model_size,
  const CostmapPolicy & policy)
{
  costmap.validate();
  policy.validate();
  if (!costmap.inBounds(start) || !costmap.inBounds(goal)) {
    throw std::out_of_range("model-grid endpoint is outside costmap");
  }
  if (model_size != 64 && model_size != 128) {
    throw std::invalid_argument("model_size must be 64 or 128");
  }

  ModelGrid result;
  auto & transform = result.transform;
  transform.source_width = costmap.width;
  transform.source_height = costmap.height;
  transform.model_size = model_size;
  const auto source_extent = std::max(costmap.width, costmap.height);
  const auto rounded_scaled = [model_size, source_extent](std::size_t extent) {
      const auto numerator = extent * model_size;
      auto quotient = numerator / source_extent;
      const auto remainder = numerator % source_extent;
      if (remainder > source_extent - remainder ||
        (remainder == source_extent - remainder && quotient % 2 == 1))
      {
        ++quotient;
      }
      return std::max<std::size_t>(1, std::min(model_size, quotient));
    };
  transform.content_width = rounded_scaled(costmap.width);
  transform.content_height = rounded_scaled(costmap.height);
  transform.offset_x = (model_size - transform.content_width) / 2;
  transform.offset_y = (model_size - transform.content_height) / 2;

  const auto collision = collisionMask(costmap, policy);
  result.start_in_collision = collision[costmap.index(start)] != 0;
  result.goal_in_collision = collision[costmap.index(goal)] != 0;
  result.obstacle_grid.assign(model_size * model_size, 1);

  std::vector<std::size_t> prefix((costmap.width + 1) * (costmap.height + 1), 0);
  const auto prefix_width = costmap.width + 1;
  for (std::size_t y = 0; y < costmap.height; ++y) {
    std::size_t row_sum = 0;
    for (std::size_t x = 0; x < costmap.width; ++x) {
      row_sum += collision[y * costmap.width + x];
      prefix[(y + 1) * prefix_width + (x + 1)] =
        prefix[y * prefix_width + (x + 1)] + row_sum;
    }
  }

  for (std::size_t model_y = 0; model_y < transform.content_height; ++model_y) {
    const std::size_t y0 = model_y * costmap.height / transform.content_height;
    const std::size_t y1 = ((model_y + 1) * costmap.height +
      transform.content_height - 1) / transform.content_height;
    for (std::size_t model_x = 0; model_x < transform.content_width; ++model_x) {
      const std::size_t x0 = model_x * costmap.width / transform.content_width;
      const std::size_t x1 = ((model_x + 1) * costmap.width +
        transform.content_width - 1) / transform.content_width;
      const std::size_t blocked =
        prefix[y1 * prefix_width + x1] - prefix[y0 * prefix_width + x1] -
        prefix[y1 * prefix_width + x0] + prefix[y0 * prefix_width + x0];
      const std::size_t target_x = transform.offset_x + model_x;
      const std::size_t target_y = transform.offset_y + model_y;
      result.obstacle_grid[target_y * model_size + target_x] =
        static_cast<std::uint8_t>(blocked == (x1 - x0) * (y1 - y0));
    }
  }

  const auto map_to_model = [&](Cell cell) {
      const auto x = transform.offset_x + std::min(
        transform.content_width - 1,
        static_cast<std::size_t>((static_cast<double>(cell.x) + 0.5) *
        transform.content_width / costmap.width));
      const auto y = transform.offset_y + std::min(
        transform.content_height - 1,
        static_cast<std::size_t>((static_cast<double>(cell.y) + 0.5) *
        transform.content_height / costmap.height));
      return Cell{static_cast<int>(x), static_cast<int>(y)};
    };
  result.start_model = map_to_model(start);
  result.goal_model = map_to_model(goal);
  if (!result.start_in_collision) {
    result.obstacle_grid[static_cast<std::size_t>(result.start_model.y) * model_size +
      static_cast<std::size_t>(result.start_model.x)] = 0;
  }
  if (!result.goal_in_collision) {
    result.obstacle_grid[static_cast<std::size_t>(result.goal_model.y) * model_size +
      static_cast<std::size_t>(result.goal_model.x)] = 0;
  }
  return result;
}

void CostmapPolicy::validate() const
{
  if (collision_threshold < 1 || collision_threshold > kLethalObstacle) {
    throw std::invalid_argument("collision_threshold must be in [1, 254]");
  }
  for (const double value : {
      inflation_cost_penalty, unknown_cost_penalty, additional_footprint_radius_m})
  {
    if (!std::isfinite(value) || value < 0.0) {
      throw std::invalid_argument("costmap policy penalties must be finite and non-negative");
    }
  }
}

double AStarCore::octileDistance(Cell cell, Cell goal, double resolution)
{
  int dx = std::abs(goal.x - cell.x);
  int dy = std::abs(goal.y - cell.y);
  if (dx < dy) {
    std::swap(dx, dy);
  }
  return (static_cast<double>(dx) + (std::sqrt(2.0) - 1.0) * static_cast<double>(dy)) *
         resolution;
}

SearchResult AStarCore::search(
  const Costmap & costmap, Cell start, Cell goal, const SearchOptions & options) const
{
  costmap.validate();
  options.policy.validate();
  if (!std::isfinite(options.max_heuristic_multiplier) || options.max_heuristic_multiplier < 1.0) {
    throw std::invalid_argument("max_heuristic_multiplier must be finite and >= 1");
  }

  SearchResult result;
  if (!costmap.inBounds(start)) {
    result.reason = "invalid_start";
    return result;
  }
  if (!costmap.inBounds(goal)) {
    result.reason = "invalid_goal";
    return result;
  }
  const auto collision = collisionMask(costmap, options.policy);
  const auto start_index = costmap.index(start);
  const auto goal_index = costmap.index(goal);
  if (collision[start_index]) {
    result.reason = "start_in_collision";
    return result;
  }
  if (collision[goal_index]) {
    result.reason = "goal_in_collision";
    return result;
  }
  if (options.cancellation && options.cancellation()) {
    result.reason = "canceled";
    result.canceled = true;
    return result;
  }
  if (start == goal) {
    result.found = true;
    result.path = {start};
    result.metrics.path_cost = 0.0;
    result.reason = "start_equals_goal";
    return result;
  }

  if (options.correction_factor) {
    result.metrics.heuristic_mode = "upath";
  }
  auto heuristic = [&](Cell cell) {
      const double baseline = octileDistance(cell, goal, costmap.resolution);
      if (baseline == 0.0 || !options.correction_factor) {
        return baseline;
      }
      const auto factor_value = options.correction_factor(cell);
      if (!factor_value || !std::isfinite(*factor_value)) {
        ++result.metrics.heuristic_fallbacks;
        return baseline;
      }
      const double minimum_factor = 1.0 / options.max_heuristic_multiplier;
      const double guarded_factor = std::min(1.0, std::max(minimum_factor, *factor_value));
      const double candidate = baseline / guarded_factor;
      const double maximum = baseline * options.max_heuristic_multiplier;
      if (*factor_value < minimum_factor || *factor_value > 1.0 || candidate > maximum) {
        ++result.metrics.heuristic_clamps;
      }
      if (!std::isfinite(candidate) || candidate < 0.0) {
        ++result.metrics.heuristic_fallbacks;
        return baseline;
      }
      return std::min(candidate, maximum);
    };

  if (options.cancellation && options.cancellation()) {
    result.reason = "canceled";
    result.canceled = true;
    return result;
  }

  const auto multipliers = traversalMultipliers(options.policy);
  const auto cell_count = costmap.data.size();
  std::vector<double> g_score(cell_count, std::numeric_limits<double>::infinity());
  std::vector<std::ptrdiff_t> parents(cell_count, -1);
  std::vector<std::uint8_t> closed(cell_count, 0);
  g_score[start_index] = 0.0;
  std::size_t insertion_order = 0;
  std::priority_queue<QueueEntry, std::vector<QueueEntry>, QueueLater> open;
  open.push(QueueEntry{heuristic(start), insertion_order++, 0.0, start_index});
  const auto search_started = std::chrono::steady_clock::now();
  auto set_search_time = [&]() {
      result.metrics.search_time_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - search_started).count();
    };

  while (!open.empty()) {
    if (options.cancellation && options.cancellation()) {
      set_search_time();
      result.reason = "canceled";
      result.canceled = true;
      return result;
    }
    const auto entry = open.top();
    open.pop();
    if (closed[entry.cell_index] || entry.path_cost > g_score[entry.cell_index]) {
      continue;
    }
    closed[entry.cell_index] = 1;
    ++result.metrics.expansions;
    if (entry.cell_index == goal_index) {
      result.found = true;
      result.path = reconstruct(parents, start_index, goal_index, costmap.width);
      result.metrics.path_cost = g_score[entry.cell_index];
      set_search_time();
      result.reason = "path_found";
      return result;
    }

    const Cell current = costmap.cell(entry.cell_index);
    const double current_g = g_score[entry.cell_index];
    for (const auto & move : kMoves) {
      const Cell neighbor{current.x + move.dx, current.y + move.dy};
      if (!costmap.inBounds(neighbor)) {
        continue;
      }
      const auto neighbor_index = costmap.index(neighbor);
      if (collision[neighbor_index] || closed[neighbor_index]) {
        continue;
      }
      if (move.dx != 0 && move.dy != 0) {
        if (collision[costmap.index(Cell{neighbor.x, current.y})] ||
          collision[costmap.index(Cell{current.x, neighbor.y})])
        {
          continue;
        }
      }
      const double edge_cost = move.geometric_cost * costmap.resolution *
        multipliers[costmap.data[neighbor_index]];
      const double tentative = current_g + edge_cost;
      if (!std::isfinite(tentative) || tentative >= g_score[neighbor_index]) {
        continue;
      }
      g_score[neighbor_index] = tentative;
      parents[neighbor_index] = static_cast<std::ptrdiff_t>(entry.cell_index);
      double estimate = heuristic(neighbor);
      if (!std::isfinite(estimate) || estimate < 0.0) {
        ++result.metrics.heuristic_fallbacks;
        estimate = octileDistance(neighbor, goal, costmap.resolution);
      }
      open.push(QueueEntry{
        tentative + estimate, insertion_order++, tentative, neighbor_index});
    }
  }

  set_search_time();
  result.reason = "no_path";
  return result;
}

bool AStarCore::validatePath(
  const Costmap & costmap, const std::vector<Cell> & path, const CostmapPolicy & policy)
{
  costmap.validate();
  policy.validate();
  if (path.empty()) {
    return false;
  }
  const auto collision = collisionMask(costmap, policy);
  std::optional<Cell> previous;
  for (const Cell cell : path) {
    if (!costmap.inBounds(cell) || collision[costmap.index(cell)]) {
      return false;
    }
    if (previous) {
      const int dx = cell.x - previous->x;
      const int dy = cell.y - previous->y;
      if (std::max(std::abs(dx), std::abs(dy)) != 1) {
        return false;
      }
      if (dx != 0 && dy != 0 &&
        (collision[costmap.index(Cell{cell.x, previous->y})] ||
        collision[costmap.index(Cell{previous->x, cell.y})]))
      {
        return false;
      }
    }
    previous = cell;
  }
  return true;
}

std::optional<double> AStarCore::calculatePathCost(
  const Costmap & costmap, const std::vector<Cell> & path, const CostmapPolicy & policy)
{
  if (!validatePath(costmap, path, policy)) {
    return std::nullopt;
  }
  const auto multipliers = traversalMultipliers(policy);
  double total = 0.0;
  for (std::size_t index = 1; index < path.size(); ++index) {
    const int dx = std::abs(path[index].x - path[index - 1].x);
    const int dy = std::abs(path[index].y - path[index - 1].y);
    const double geometric = dx != 0 && dy != 0 ? std::sqrt(2.0) : 1.0;
    total += geometric * costmap.resolution *
      multipliers[costmap.data[costmap.index(path[index])]];
  }
  return total;
}

}  // namespace upath_nav2_planner::core
