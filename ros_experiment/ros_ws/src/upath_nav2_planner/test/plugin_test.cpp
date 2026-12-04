#include <gtest/gtest.h>
#include <pluginlib/class_loader.hpp>
#include <nav2_core/global_planner.hpp>
TEST(UPathPlugin, DiscoverAndConstruct) {
  pluginlib::ClassLoader<nav2_core::GlobalPlanner> loader("nav2_core", "nav2_core::GlobalPlanner");
  EXPECT_TRUE(loader.isClassAvailable("upath_nav2_planner::UPathPlanner"));
  auto instance = loader.createSharedInstance("upath_nav2_planner::UPathPlanner");
  ASSERT_NE(instance, nullptr);
  instance->cleanup();
}
