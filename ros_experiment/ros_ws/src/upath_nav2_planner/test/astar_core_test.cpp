#include "upath_nav2_planner/astar_core.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace {
using Json = nlohmann::json;
using upath_nav2_planner::core::AStarCore;
using upath_nav2_planner::core::Cell;
using upath_nav2_planner::core::Costmap;
using upath_nav2_planner::core::CostmapPolicy;
using upath_nav2_planner::core::SearchOptions;

#ifndef UPATH_ASTAR_GOLDEN_DIR
#error "UPATH_ASTAR_GOLDEN_DIR is required"
#endif

Json readJson(const std::string & path)
{
  std::ifstream stream(path);
  if (!stream) {
    throw std::runtime_error("cannot open " + path);
  }
  Json value;
  stream >> value;
  return value;
}

Cell readCell(const Json & value)
{
  return Cell{value.at(0).get<int>(), value.at(1).get<int>()};
}

Costmap readCostmap(const Json & value)
{
  Costmap result;
  result.width = value.at("width").get<std::size_t>();
  result.height = value.at("height").get<std::size_t>();
  result.resolution = value.at("resolution").get<double>();
  result.origin_x = value.at("origin_x").get<double>();
  result.origin_y = value.at("origin_y").get<double>();
  result.data = value.at("data").get<std::vector<std::uint8_t>>();
  return result;
}

CostmapPolicy readPolicy(const Json & value)
{
  CostmapPolicy result;
  result.allow_unknown = value.at("allow_unknown").get<bool>();
  result.collision_threshold = value.at("collision_threshold").get<int>();
  result.inflation_cost_penalty = value.at("inflation_cost_penalty").get<double>();
  result.unknown_cost_penalty = value.at("unknown_cost_penalty").get<double>();
  result.additional_footprint_radius_m =
    value.at("additional_footprint_radius_m").get<double>();
  return result;
}

std::vector<Cell> readPath(const Json & value)
{
  std::vector<Cell> result;
  result.reserve(value.size());
  for (const auto & cell : value) {
    result.push_back(readCell(cell));
  }
  return result;
}

void expectCostClose(double expected, double actual, double absolute, double relative)
{
  const double tolerance = std::max(
    absolute, relative * std::max(std::abs(expected), std::abs(actual)));
  EXPECT_LE(std::abs(expected - actual), tolerance) << std::setprecision(17) <<
    "expected=" << expected << " actual=" << actual << " tolerance=" << tolerance;
}

class GoldenCases : public ::testing::TestWithParam<std::string> {};

TEST_P(GoldenCases, ExactlyMatchesPythonReference)
{
  const std::string golden_root = UPATH_ASTAR_GOLDEN_DIR;
  const Json manifest = readJson(golden_root + "/manifest.json");
  const auto entry = std::find_if(
    manifest.at("cases").begin(), manifest.at("cases").end(),
    [&](const Json & item) {return item.at("case_id").get<std::string>() == GetParam();});
  ASSERT_NE(entry, manifest.at("cases").end());
  const Json fixture = readJson(golden_root + "/" + entry->at("file").get<std::string>());
  const Json & input = fixture.at("input");
  const Json & expected = fixture.at("expected");
  const Costmap costmap = readCostmap(input.at("costmap"));
  SearchOptions options;
  options.policy = readPolicy(input.at("policy"));
  options.max_heuristic_multiplier =
    input.at("planner").at("max_heuristic_multiplier").get<double>();

  const auto actual = AStarCore{}.search(
    costmap, readCell(input.at("start")), readCell(input.at("goal")), options);
  const auto expected_path = readPath(expected.at("path_cells"));

  EXPECT_EQ(actual.found, expected.at("found").get<bool>());
  EXPECT_EQ(actual.reason, expected.at("reason").get<std::string>());
  EXPECT_EQ(actual.metrics.heuristic_mode, expected.at("heuristic_mode").get<std::string>());
  EXPECT_EQ(actual.metrics.expansions, expected.at("expansions").get<std::size_t>());
  EXPECT_EQ(actual.path, expected_path);
  if (expected.at("path_cost").is_null()) {
    EXPECT_FALSE(actual.metrics.path_cost.has_value());
  } else {
    ASSERT_TRUE(actual.metrics.path_cost.has_value());
    const auto & cost_rule = manifest.at("comparison").at("path_cost");
    const double expected_cost = expected.at("path_cost").get<double>();
    expectCostClose(
      expected_cost, *actual.metrics.path_cost,
      cost_rule.at("absolute_tolerance").get<double>(),
      cost_rule.at("relative_tolerance").get<double>());
    EXPECT_TRUE(AStarCore::validatePath(costmap, actual.path, options.policy));
    const auto recomputed = AStarCore::calculatePathCost(costmap, actual.path, options.policy);
    ASSERT_TRUE(recomputed.has_value());
    expectCostClose(expected_cost, *recomputed, 0.0, 0.0);
  }
}

INSTANTIATE_TEST_SUITE_P(
  PythonGolden, GoldenCases,
  ::testing::Values(
    "benchmark_open", "benchmark_narrow", "benchmark_topology",
    "occupied_start", "occupied_goal", "no_path", "diagonal_corner_cutting",
    "unknown_blocked", "unknown_allowed", "inflation_costs"));

TEST(AStarCoreBehavior, CancellationStopsSearch)
{
  Costmap map{100, 100, 0.1, 0.0, 0.0, std::vector<std::uint8_t>(10000, 0)};
  int calls = 0;
  SearchOptions options;
  options.cancellation = [&calls]() {return ++calls >= 5;};
  const auto result = AStarCore{}.search(map, Cell{0, 0}, Cell{99, 99}, options);
  EXPECT_FALSE(result.found);
  EXPECT_TRUE(result.canceled);
  EXPECT_EQ(result.reason, "canceled");
  EXPECT_TRUE(result.path.empty());
}

TEST(AStarCoreBehavior, CorrectionFactorInterfaceIsOptionalAndGuarded)
{
  Costmap map{8, 8, 0.1, -1.0, 2.0, std::vector<std::uint8_t>(64, 0)};
  SearchOptions options;
  options.correction_factor = [](Cell cell) -> std::optional<double> {
      if (cell.x == 3 && cell.y == 3) {
        return std::numeric_limits<double>::quiet_NaN();
      }
      return 1.0;
    };
  const auto result = AStarCore{}.search(map, Cell{0, 0}, Cell{7, 7}, options);
  EXPECT_TRUE(result.found);
  EXPECT_EQ(result.metrics.heuristic_mode, "upath");
  EXPECT_GT(result.metrics.heuristic_fallbacks, 0u);
  EXPECT_TRUE(AStarCore::validatePath(map, result.path, options.policy));
}

TEST(AStarCoreBehavior, OriginRoundTripsCellCenters)
{
  Costmap map{7, 5, 0.2, -3.5, 4.25, std::vector<std::uint8_t>(35, 0)};
  map.validate();
  for (int y = 0; y < 5; ++y) {
    for (int x = 0; x < 7; ++x) {
      const Cell expected{x, y};
      const auto world = map.mapToWorld(expected);
      ASSERT_TRUE(map.worldToMap(world[0], world[1]).has_value());
      EXPECT_EQ(*map.worldToMap(world[0], world[1]), expected);
    }
  }
}

TEST(AStarCoreBehavior, CollisionThresholdIsConfigurable)
{
  Costmap map{3, 1, 0.1, 0.0, 0.0, {0, 100, 0}};
  SearchOptions blocked_options;
  blocked_options.policy.collision_threshold = 100;
  const auto blocked = AStarCore{}.search(map, Cell{0, 0}, Cell{2, 0}, blocked_options);
  EXPECT_FALSE(blocked.found);
  EXPECT_EQ(blocked.reason, "no_path");

  SearchOptions traversable_options;
  traversable_options.policy.collision_threshold = 101;
  const auto traversable = AStarCore{}.search(
    map, Cell{0, 0}, Cell{2, 0}, traversable_options);
  EXPECT_TRUE(traversable.found);
  EXPECT_EQ(traversable.path, (std::vector<Cell>{{0, 0}, {1, 0}, {2, 0}}));
}

TEST(AStarCoreBehavior, ModelGridMatchesPythonAdapterFixtures)
{
  struct ExpectedGrid {
    const char * case_id;
    std::uint64_t hash_64;
    std::uint64_t hash_128;
  };
  constexpr std::array<ExpectedGrid, 10> expected{{
    {"benchmark_open", 0x7c744ffd323aa261ULL, 0x8d26f0c069d6d595ULL},
    {"benchmark_narrow", 0x2229f7d1a2e6aa3dULL, 0x592ff6c66b438739ULL},
    {"benchmark_topology", 0x213a4c4ac0bc6849ULL, 0x951a21ef0e662db9ULL},
    {"occupied_start", 0x7109c572efe019e5ULL, 0x8280ed4f4bb51e52ULL},
    {"occupied_goal", 0xf2a0c371c4d4f5e5ULL, 0x2c1ac193e51642e4ULL},
    {"no_path", 0xe9652b9abf6bb759ULL, 0xde665b71c8ff326dULL},
    {"diagonal_corner_cutting", 0x9fcd250ab9a86b25ULL, 0x509b43be463b4325ULL},
    {"unknown_blocked", 0x59e0bd37fb82710dULL, 0xbc5ee37b6ffd9a13ULL},
    {"unknown_allowed", 0x66b20948d23aca25ULL, 0x01a3ad763e380fa5ULL},
    {"inflation_costs", 0x85feb1ce93e1a8e5ULL, 0x1b82494395b4ba25ULL},
  }};
  for (const auto & fixture : expected) {
    const Json input = readJson(
      std::string(UPATH_ASTAR_GOLDEN_DIR) + "/cases/" + fixture.case_id + ".json").at("input");
    const auto costmap = readCostmap(input.at("costmap"));
    const auto policy = readPolicy(input.at("policy"));
    for (const auto size : {64u, 128u}) {
      const auto grid = AStarCore::prepareModelGrid(
        costmap, readCell(input.at("start")), readCell(input.at("goal")), size, policy);
      std::uint64_t hash = 14695981039346656037ULL;
      for (auto value : grid.obstacle_grid) {
        hash = (hash ^ value) * 1099511628211ULL;
      }
      EXPECT_EQ(hash, size == 64 ? fixture.hash_64 : fixture.hash_128)
        << fixture.case_id << " size=" << size;
      EXPECT_EQ(grid.transform.model_size, size);
      EXPECT_EQ(grid.obstacle_grid.size(), size * size);
    }
  }
}

TEST(AStarCoreBehavior, ModelGridPreservesPythonLetterboxOnNonsquareMap)
{
  Costmap map{157, 23, 0.1, 0.0, 0.0, std::vector<std::uint8_t>(157 * 23)};
  for (int y = 0; y < 23; ++y) {
    for (int x = 0; x < 157; ++x) {
      map.data[static_cast<std::size_t>(y * 157 + x)] =
        (x * 7 + y * 11) % 13 < 3 ? 254 : 0;
    }
  }
  for (const auto size : {64u, 128u}) {
    const auto grid = AStarCore::prepareModelGrid(
      map, Cell{0, 0}, Cell{156, 22}, size);
    std::uint64_t hash = 14695981039346656037ULL;
    for (auto value : grid.obstacle_grid) {
      hash = (hash ^ value) * 1099511628211ULL;
    }
    EXPECT_EQ(hash, size == 64 ? 0x85feb1ce93e1a8e5ULL : 0xc3338a96a3f469a5ULL);
    EXPECT_EQ(grid.transform.content_height, size == 64 ? 9u : 19u);
    EXPECT_EQ(grid.transform.offset_y, size == 64 ? 27u : 54u);
  }
}

}  // namespace
