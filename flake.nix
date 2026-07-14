{
  description = "computer-use-linux — Linux desktop control over MCP (AT-SPI trees, screenshots, input synthesis, OpenCV template matching)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = { self, nixpkgs, flake-utils, rust-overlay }:
    flake-utils.lib.eachSystem [ "x86_64-linux" "aarch64-linux" ] (system:
      let
        pkgs = import nixpkgs {
          inherit system;
          overlays = [ rust-overlay.overlays.default ];
        };
        rustToolchain = pkgs.rust-bin.stable.latest.default;
        rustPlatform = pkgs.makeRustPlatform {
          cargo = rustToolchain;
          rustc = rustToolchain;
        };
        cargoToml = builtins.fromTOML (builtins.readFile ./Cargo.toml);
      in
      {
        packages = rec {
          default = computer-use-linux;
          computer-use-linux = rustPlatform.buildRustPackage {
            pname = "computer-use-linux";
            version = cargoToml.package.version;
            src = self;
            cargoLock.lockFile = ./Cargo.lock;

            # The opencv crate generates bindings at build time (libclang) and
            # links the system OpenCV discovered through pkg-config (opencv4).
            nativeBuildInputs = [
              pkgs.pkg-config
              pkgs.clang
            ];
            buildInputs = [ pkgs.opencv ];
            env.LIBCLANG_PATH = "${pkgs.libclang.lib}/lib";

            meta = {
              description = "Linux desktop control over MCP — AT-SPI trees, screenshots, input synthesis, OpenCV template matching";
              homepage = "https://github.com/agent-sh/computer-use-linux";
              license = pkgs.lib.licenses.mit;
              platforms = pkgs.lib.platforms.linux;
              mainProgram = "computer-use-linux";
            };
          };
        };

        devShells.default = pkgs.mkShell {
          packages = [
            (rustToolchain.override {
              extensions = [ "rust-src" "clippy" "rustfmt" "rust-analyzer" ];
            })
            pkgs.pkg-config
            pkgs.clang
            pkgs.opencv
            # Runtime companions for local testing.
            pkgs.ydotool
            pkgs.gnome-screenshot
          ];
          env.LIBCLANG_PATH = "${pkgs.libclang.lib}/lib";
        };
      });
}
