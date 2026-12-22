#include <algorithm>
#include <cmath>
#include <memory>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <pugixml.hpp>

#include "openmc/cell.h"
#include "openmc/constants.h"
#include "openmc/surface.h"

using namespace openmc;

namespace {

template<typename T>
std::unique_ptr<T> make_surface(
  pugi::xml_document& doc, int id, const char* type, const char* coeffs)
{
  pugi::xml_node n = doc.append_child("surface");
  n.append_attribute("id") = id;
  n.append_attribute("type") = type;
  n.append_attribute("coeffs") = coeffs;
  return std::make_unique<T>(n);
}

} // anonymous namespace

TEST_CASE("Expand bounding box to include points")
{
  BoundingBox bbox = BoundingBox::inverted();

  bbox.expand({1.0, -2.0, 3.0});
  CHECK(bbox.min.x == 1.0);
  CHECK(bbox.min.y == -2.0);
  CHECK(bbox.min.z == 3.0);
  CHECK(bbox.max.x == 1.0);
  CHECK(bbox.max.y == -2.0);
  CHECK(bbox.max.z == 3.0);

  bbox.expand({-4.0, 0.0, 2.0});
  CHECK(bbox.min.x == -4.0);
  CHECK(bbox.min.y == -2.0);
  CHECK(bbox.min.z == 2.0);
  CHECK(bbox.max.x == 1.0);
  CHECK(bbox.max.y == 0.0);
  CHECK(bbox.max.z == 3.0);
}

TEST_CASE("General plane bounding box")
{
  pugi::xml_document doc;

  SECTION("Exactly axis-aligned planes bound one axis only")
  {
    // +x normal: the positive half-space starts at x = D/A
    auto px = make_surface<SurfacePlane>(doc, 1, "plane", "1.0 0.0 0.0 5.0");
    BoundingBox pos = px->bounding_box(true);
    CHECK(pos.min.x == Catch::Approx(5.0));
    CHECK(pos.min.y == -INFTY);
    CHECK(pos.min.z == -INFTY);
    CHECK(pos.max.x == INFTY);

    BoundingBox neg = px->bounding_box(false);
    CHECK(neg.max.x == Catch::Approx(5.0));
    CHECK(neg.min.x == -INFTY);
    CHECK(neg.max.y == INFTY);

    // -y normal: the sense of the bound flips with the sign of the normal
    auto ny = make_surface<SurfacePlane>(doc, 2, "plane", "0.0 -1.0 0.0 3.0");
    BoundingBox ny_pos = ny->bounding_box(true);
    CHECK(ny_pos.max.y == Catch::Approx(-3.0));
    CHECK(ny_pos.min.y == -INFTY);
    CHECK(ny_pos.min.x == -INFTY);

    BoundingBox ny_neg = ny->bounding_box(false);
    CHECK(ny_neg.min.y == Catch::Approx(-3.0));
    CHECK(ny_neg.max.y == INFTY);
  }

  SECTION("Coefficients need not be normalized")
  {
    // 4z - 10 = 0 is the same plane as z = 2.5
    auto pz = make_surface<SurfacePlane>(doc, 3, "plane", "0.0 0.0 4.0 10.0");
    CHECK(pz->bounding_box(true).min.z == Catch::Approx(2.5));
    CHECK(pz->bounding_box(false).max.z == Catch::Approx(2.5));
  }

  SECTION("Rotation roundoff is still axis aligned (issue #2632)")
  {
    // The surface s64 from the reported model: a y-plane at -1.3 written with
    // cos(pi/2) in the x and z slots.
    auto p = make_surface<SurfacePlane>(
      doc, 4, "plane", "6.123233995736766e-17 1.0 6.123233995736766e-17 -1.3");
    BoundingBox pos = p->bounding_box(true);
    CHECK(pos.min.y == Catch::Approx(-1.3));
    // The two off-axis directions must stay unbounded
    CHECK(pos.min.x == -INFTY);
    CHECK(pos.min.z == -INFTY);
    CHECK(pos.max.x == INFTY);
    CHECK(pos.max.z == INFTY);
  }

  SECTION("Oblique planes bound nothing")
  {
    auto p = make_surface<SurfacePlane>(
      doc, 5, "plane", "0.7071067811865476 0.0 0.7071067811865476 11.45");
    for (bool side : {false, true}) {
      BoundingBox bb = p->bounding_box(side);
      CHECK(bb.min.x == -INFTY);
      CHECK(bb.min.y == -INFTY);
      CHECK(bb.min.z == -INFTY);
      CHECK(bb.max.x == INFTY);
      CHECK(bb.max.y == INFTY);
      CHECK(bb.max.z == INFTY);
    }
  }

  SECTION("A plane tilted well beyond tolerance bounds nothing")
  {
    // 1e-5 is far outside PLANE_ALIGNMENT_TOL, so this must not be treated as
    // an x-plane, and in particular must not acquire a bound on y.
    auto p = make_surface<SurfacePlane>(doc, 6, "plane", "1.0 1e-5 0.0 5.0");
    BoundingBox bb = p->bounding_box(true);
    CHECK(bb.min.x == -INFTY);
    CHECK(bb.min.y == -INFTY);
  }

  SECTION("An off-axis coefficient above tolerance bounds nothing")
  {
    // Although the x component of the normalized normal is within
    // PLANE_ALIGNMENT_TOL of one, the y component is above the tolerance.
    auto p = make_surface<SurfacePlane>(doc, 7, "plane", "1.0 1e-11 0.0 5.0");
    for (bool side : {false, true}) {
      BoundingBox bb = p->bounding_box(side);
      CHECK(bb.min.x == -INFTY);
      CHECK(bb.min.y == -INFTY);
      CHECK(bb.min.z == -INFTY);
      CHECK(bb.max.x == INFTY);
      CHECK(bb.max.y == INFTY);
      CHECK(bb.max.z == INFTY);
    }
  }

  SECTION("A degenerate plane bounds nothing")
  {
    auto p = make_surface<SurfacePlane>(doc, 8, "plane", "0.0 0.0 0.0 1.0");
    BoundingBox bb = p->bounding_box(true);
    CHECK(bb.min.x == -INFTY);
    CHECK(bb.max.x == INFTY);
  }
}

TEST_CASE("Torus bounding box")
{
  pugi::xml_document doc;

  // x0 y0 z0 A B C, so the interior spans +/-B along the axis of revolution
  // and +/-(A + C) in the perpendicular directions.
  SECTION("x-torus")
  {
    auto t = make_surface<SurfaceXTorus>(
      doc, 1, "x-torus", "1.0 2.0 3.0 5.0 0.5 0.25");
    BoundingBox in = t->bounding_box(false);
    CHECK(in.min.x == Catch::Approx(0.5));
    CHECK(in.max.x == Catch::Approx(1.5));
    CHECK(in.min.y == Catch::Approx(-3.25));
    CHECK(in.max.y == Catch::Approx(7.25));
    CHECK(in.min.z == Catch::Approx(-2.25));
    CHECK(in.max.z == Catch::Approx(8.25));

    // The exterior of a torus is unbounded
    BoundingBox out = t->bounding_box(true);
    CHECK(out.min.x == -INFTY);
    CHECK(out.max.z == INFTY);
  }

  SECTION("y-torus")
  {
    auto t = make_surface<SurfaceYTorus>(
      doc, 2, "y-torus", "1.0 2.0 3.0 5.0 0.5 0.25");
    BoundingBox in = t->bounding_box(false);
    CHECK(in.min.y == Catch::Approx(1.5));
    CHECK(in.max.y == Catch::Approx(2.5));
    CHECK(in.min.x == Catch::Approx(-4.25));
    CHECK(in.max.x == Catch::Approx(6.25));
    CHECK(in.min.z == Catch::Approx(-2.25));
    CHECK(in.max.z == Catch::Approx(8.25));

    CHECK(t->bounding_box(true).max.y == INFTY);
  }

  SECTION("z-torus")
  {
    auto t = make_surface<SurfaceZTorus>(
      doc, 3, "z-torus", "1.0 2.0 3.0 5.0 0.5 0.25");
    BoundingBox in = t->bounding_box(false);
    CHECK(in.min.z == Catch::Approx(2.5));
    CHECK(in.max.z == Catch::Approx(3.5));
    CHECK(in.min.x == Catch::Approx(-4.25));
    CHECK(in.max.x == Catch::Approx(6.25));
    CHECK(in.min.y == Catch::Approx(-3.25));
    CHECK(in.max.y == Catch::Approx(7.25));

    CHECK(t->bounding_box(true).min.z == -INFTY);
  }
}

TEST_CASE("Torus with a general axis matches a z-torus in a rotated frame")
{
  pugi::xml_document doc;

  // Orthonormal frame (f1, f2, d) with the axis of revolution along d
  Position r0 {1.0, -2.0, 0.5};
  Direction d {1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0};
  Direction f1 {2.0 / 3.0, 1.0 / 3.0, -2.0 / 3.0};
  Direction f2 {-2.0 / 3.0, 2.0 / 3.0, -1.0 / 3.0};
  auto to_global = [&](Position p) { return p.x * f1 + p.y * f2 + p.z * d; };

  // The axis is given unnormalized to check that it gets normalized
  auto t = make_surface<SurfaceTorus>(
    doc, 1, "torus", "1.0 -2.0 0.5 5.0 1.5 1.0 0.5 1.0 1.0");
  auto z =
    make_surface<SurfaceZTorus>(doc, 2, "z-torus", "0.0 0.0 0.0 5.0 1.5 1.0");

  const Position points[] = {{0.0, 0.0, 0.0}, {5.0, 0.0, 0.0}, {-3.0, 2.0, 0.7},
    {6.2, 0.3, -0.4}, {0.0, -4.5, 1.2}, {9.0, 9.0, 9.0}};
  const Direction dirs[] = {
    {1.0, 0.0, 0.0}, {0.0, 0.6, 0.8}, {0.48, -0.6, 0.64}, {-0.36, 0.48, -0.8}};

  for (const auto& p : points) {
    Position r = r0 + to_global(p);
    CHECK(t->evaluate(r) == Catch::Approx(z->evaluate(p)).margin(1e-12));

    for (const auto& u : dirs) {
      double dist_z = z->distance(p, u, false);
      double dist_t = t->distance(r, to_global(u), false);
      if (dist_z == INFTY) {
        CHECK(dist_t == INFTY);
      } else {
        CHECK(dist_t == Catch::Approx(dist_z).epsilon(1e-9));
      }
    }
  }

  // Normals at points on the surface
  for (double phi : {0.3, 1.7, 4.0}) {
    for (double theta : {0.0, 2.0, 5.5}) {
      double rho = 5.0 + 1.0 * std::cos(phi);
      Position p {
        rho * std::cos(theta), rho * std::sin(theta), 1.5 * std::sin(phi)};
      Direction n_z = to_global(z->normal(p));
      Direction n_t = t->normal(r0 + to_global(p));
      CHECK(n_t.x == Catch::Approx(n_z.x).margin(1e-12));
      CHECK(n_t.y == Catch::Approx(n_z.y).margin(1e-12));
      CHECK(n_t.z == Catch::Approx(n_z.z).margin(1e-12));
    }
  }
}

TEST_CASE("Torus with a general axis bounding box")
{
  pugi::xml_document doc;

  SECTION("An axis along z gives the z-torus box")
  {
    auto t = make_surface<SurfaceTorus>(
      doc, 1, "torus", "1.0 2.0 3.0 5.0 0.5 0.25 0.0 0.0 2.0");
    BoundingBox in = t->bounding_box(false);
    CHECK(in.min.z == Catch::Approx(2.5));
    CHECK(in.max.z == Catch::Approx(3.5));
    CHECK(in.min.x == Catch::Approx(-4.25));
    CHECK(in.max.x == Catch::Approx(6.25));
    CHECK(in.min.y == Catch::Approx(-3.25));
    CHECK(in.max.y == Catch::Approx(7.25));
    CHECK(t->bounding_box(true).min.z == -INFTY);
  }

  SECTION("A tilted axis gives the tightest box")
  {
    // Axis (1, 2, 2)/3 in the frame of the previous test
    auto t = make_surface<SurfaceTorus>(
      doc, 2, "torus", "0.0 0.0 0.0 5.0 1.5 1.0 1.0 2.0 2.0");
    Direction d {1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0};
    Direction f1 {2.0 / 3.0, 1.0 / 3.0, -2.0 / 3.0};
    Direction f2 {-2.0 / 3.0, 2.0 / 3.0, -1.0 / 3.0};

    // Sample the surface and find its extent
    Position lo {INFTY, INFTY, INFTY};
    Position hi {-INFTY, -INFTY, -INFTY};
    int n = 720;
    for (int i = 0; i < n; ++i) {
      double theta = 2.0 * PI * i / n;
      for (int j = 0; j < n; ++j) {
        double phi = 2.0 * PI * j / n;
        double rho = 5.0 + 1.0 * std::cos(phi);
        Position p = rho * std::cos(theta) * f1 + rho * std::sin(theta) * f2 +
                     1.5 * std::sin(phi) * d;
        for (int k = 0; k < 3; ++k) {
          lo[k] = std::min(lo[k], p[k]);
          hi[k] = std::max(hi[k], p[k]);
        }
      }
    }

    BoundingBox in = t->bounding_box(false);
    for (int k = 0; k < 3; ++k) {
      CHECK(in.min[k] <= lo[k]);
      CHECK(in.max[k] >= hi[k]);
      CHECK(in.min[k] == Catch::Approx(lo[k]).margin(1e-3));
      CHECK(in.max[k] == Catch::Approx(hi[k]).margin(1e-3));
    }
  }
}

TEST_CASE("Torus exit is found from a point on the surface")
{
  // Rays from the center of a torus with a narrow hole enter the tube through
  // the inner wall. From that point on the surface the exit on the far side
  // must be found: with the starting root, t = 0, left in the quartic, some of
  // these rays came back with no real roots and never left the torus.
  pugi::xml_document doc;
  auto z = make_surface<SurfaceZTorus>(doc, 1, "z-torus", "0 0 0 2.1 2.0 2.0");
  auto t =
    make_surface<SurfaceTorus>(doc, 2, "torus", "0 0 0 2.1 2.0 2.0 1 2 2");

  for (const Surface* s : {static_cast<const Surface*>(z.get()),
         static_cast<const Surface*>(t.get())}) {
    int n_missed = 0;
    for (int i = 0; i < 90; ++i) {
      for (int j = 1; j < 90; ++j) {
        double phi = i * PI / 45.0;
        double mu = std::cos(j * PI / 90.0);
        double sin_theta = std::sqrt(1.0 - mu * mu);
        Direction u {sin_theta * std::cos(phi), sin_theta * std::sin(phi), mu};
        double t_enter = s->distance({0.0, 0.0, 0.0}, u, false);
        if (t_enter == INFTY)
          continue;
        Position r = t_enter * u;
        double t_exit = s->distance(r, u, true);
        if (t_exit == INFTY) {
          ++n_missed;
        } else {
          CHECK(std::abs(s->evaluate(r + t_exit * u)) < 1e-8);
        }
      }
    }
    CHECK(n_missed == 0);
  }
}
