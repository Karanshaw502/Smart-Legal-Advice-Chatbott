/* ============================================================
   Smart Legal Advice Chatbot - administrator sign-in
   Vanilla JavaScript. Credentials are never stored in this file.
   ============================================================ */

(function () {
  "use strict";

  var form = document.getElementById("loginForm");
  var usernameInput = document.getElementById("username");
  var passwordInput = document.getElementById("password");
  var toggleBtn = document.getElementById("togglePassword");
  var eyeOpen = toggleBtn.querySelector(".eye-open");
  var eyeClosed = toggleBtn.querySelector(".eye-closed");
  var loginBtn = document.getElementById("loginBtn");
  var btnLabel = loginBtn.querySelector(".btn-label");
  var spinner = loginBtn.querySelector(".spinner");
  var alertBox = document.getElementById("formAlert");
  var alertText = document.getElementById("alertText");
  var usernameError = document.getElementById("usernameError");
  var passwordError = document.getElementById("passwordError");
  var yearEl = document.getElementById("year");

  var csrfToken = "";
  var submissionInProgress = false;

  if (yearEl) yearEl.textContent = String(new Date().getFullYear());

  /* -------------------------- helpers -------------------------- */

  function showAlert(message) {
    alertText.textContent = message || "Unable to sign in. Please try again.";
    alertBox.hidden = false;
  }

  function clearAlert() {
    alertText.textContent = "";
    alertBox.hidden = true;
  }

  function setFieldError(element, message) {
    element.textContent = message || "";
    var input = element.id === "usernameError" ? usernameInput : passwordInput;
    if (message) input.setAttribute("aria-invalid", "true");
    else input.removeAttribute("aria-invalid");
  }

  function setLoading(loading) {
    submissionInProgress = loading;
    loginBtn.disabled = loading;
    btnLabel.textContent = loading ? "Signing in…" : "Sign in securely";
    spinner.hidden = !loading;
  }

  function validate() {
    var ok = true;
    clearAlert();
    setFieldError(usernameError, "");
    setFieldError(passwordError, "");

    var username = usernameInput.value.trim();
    var password = passwordInput.value;

    if (!username) {
      setFieldError(usernameError, "Please enter your username.");
      ok = false;
    } else if (username.length > 256) {
      setFieldError(usernameError, "Username is too long.");
      ok = false;
    }

    if (!password) {
      setFieldError(passwordError, "Please enter your password.");
      ok = false;
    } else if (password.length > 256) {
      setFieldError(passwordError, "Password is too long.");
      ok = false;
    }
    return ok;
  }

  /* ------------------------ CSRF bootstrap ---------------------- */

  function loadCsrfToken() {
    return fetch("/api/admin/csrf", {
      method: "GET",
      credentials: "same-origin",
      headers: { Accept: "application/json" },
      cache: "no-store"
    })
      .then(function (response) {
        if (!response.ok) throw new Error("csrf_unavailable");
        return response.json();
      })
      .then(function (data) {
        csrfToken = data && data.csrf_token ? data.csrf_token : "";
        if (!csrfToken) throw new Error("csrf_missing");
        if (data.admin_configured === false) {
          showAlert(
            "Administrator login is not configured. Ask the administrator to " +
            "run backend/create_admin.py and set the .env values, then restart the server."
          );
          loginBtn.disabled = true;
        }
      })
      .catch(function () {
        showAlert(
          "Could not initialise the secure sign-in form. Reload the page and " +
          "make sure the Flask server is running."
        );
        loginBtn.disabled = true;
      });
  }

  /* --------------------------- submit --------------------------- */

  function submitLogin(event) {
    event.preventDefault();
    if (submissionInProgress || loginBtn.disabled) return;
    if (!validate()) return;

    if (!csrfToken) {
      showAlert("Your security token is missing. Reload the page and try again.");
      return;
    }

    setLoading(true);
    clearAlert();

    fetch("/api/admin/login", {
      method: "POST",
      credentials: "same-origin",
      cache: "no-store",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
        "X-CSRF-Token": csrfToken
      },
      body: JSON.stringify({
        username: usernameInput.value.trim(),
        password: passwordInput.value
      })
    })
      .then(function (response) {
        return response.json().catch(function () { return null; }).then(function (data) {
          if (!response.ok) {
            var message =
              data && data.error && data.error.message
                ? data.error.message
                : "Unable to sign in. Please try again.";
            var code = data && data.error && data.error.code;
            if (code === "CSRF_INVALID") {
              message = "Your session expired. Reload the page and sign in again.";
            }
            if (code === "ADMIN_NOT_CONFIGURED") {
              message =
                "Administrator login is not configured. Set ADMIN_USERNAME and " +
                "ADMIN_PASSWORD_HASH in .env, then restart Flask.";
            }
            throw new Error(message);
          }
          return data;
        });
      })
      .then(function () {
        window.location.assign("/admin/dashboard");
      })
      .catch(function (error) {
        showAlert(error.message || "Unable to sign in. Please try again.");
        passwordInput.value = "";
        passwordInput.focus();
        setLoading(false);
      });
  }

  /* --------------------------- events --------------------------- */

  form.addEventListener("submit", submitLogin);

  usernameInput.addEventListener("input", function () {
    setFieldError(usernameError, "");
    clearAlert();
  });

  passwordInput.addEventListener("input", function () {
    setFieldError(passwordError, "");
    clearAlert();
  });

  toggleBtn.addEventListener("click", function () {
    var isPassword = passwordInput.type === "password";
    passwordInput.type = isPassword ? "text" : "password";
    eyeOpen.hidden = isPassword;
    eyeClosed.hidden = !isPassword;
    toggleBtn.setAttribute("aria-label", isPassword ? "Hide password" : "Show password");
    toggleBtn.setAttribute("aria-pressed", isPassword ? "true" : "false");
    toggleBtn.title = isPassword ? "Hide password" : "Show password";
    passwordInput.focus();
  });

  loadCsrfToken();
})();
